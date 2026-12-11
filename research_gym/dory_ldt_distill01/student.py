"""CPU-only two-state TRM-style student and host-certified LDT trace tournament."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='2'
import argparse
import json
import time
from pathlib import Path
import psutil
import torch
from torch import nn
from torch.nn import functional as F
try:
    from . import gym
except ImportError:
    import gym


class Student(nn.Module):
    def __init__(self,w):
        super().__init__(); self.w=w
        self.embed=nn.Linear((gym.N+1)*gym.N+gym.MAX_DEPTH+2,w)
        self.net=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,2*w),nn.GELU(),nn.Linear(2*w,w))
        self.yhead=nn.Linear(w,gym.N); self.zhead=nn.Linear(w,gym.N)
    def visit(self,x,y,z):
        x=self.embed(x)
        for _ in range(2): z=self.net(x+y+z)
        y=self.net(y+z)
        return y,z,self.yhead(y),self.zhead(z)


def inputs(rows):
    seq=torch.tensor([r['table']+[r['start']] for r in rows]); dep=torch.tensor([r['depth']-1 for r in rows]); fam=torch.tensor([int(r['family']=='affine') for r in rows])
    return torch.cat((F.one_hot(seq,gym.N).flatten(1),F.one_hot(dep,gym.MAX_DEPTH),F.one_hot(fam,2)),1).float()


def labels(rows,certs=None):
    cs=[gym.solve(r) if certs is None else certs[r['id']] for r in rows]
    ys=torch.tensor([c['answer'] for c in cs]); zs=torch.full((len(rows),gym.MAX_DEPTH),-100,dtype=torch.long)
    for i,c in enumerate(cs): zs[i,:len(c['states'])]=torch.tensor(c['states'])
    return ys,zs


def certify(row,pred,answer):
    # Hard LDT projection only accepts the student's proposed legal transition.
    s=row['start']; prefix=0
    for nxt in pred[:row['depth']]:
        if row['table'][s]!=nxt: break
        s=nxt; prefix+=1
    return {'prefix':prefix,'certificate':prefix==row['depth'] and s==answer}


@torch.no_grad()
def evaluate(m,rows,guard):
    out=[]
    for j in range(0,len(rows),16):
        guard(); rs=rows[j:j+16]; x=inputs(rs); y=z=torch.zeros(len(rs),m.w); yp=[]; zp=[]; drift=[]
        for _ in range(gym.MAX_DEPTH):
            old=z; y,z,yl,zl=m.visit(x,y,z); yp.append(yl.argmax(-1)); zp.append(zl.argmax(-1)); drift.append((z-old).norm(dim=-1).tolist()); guard()
        for i,r in enumerate(rs):
            answers=[int(a[i]) for a in yp]; states=[int(a[i]) for a in zp]; expected=gym.solve(r)['answer']; c=certify(r,states,answers[-1]); correct=[a==expected for a in answers]
            out.append(dict(id=r['id'],world=r['world'],family=r['family'],depth=r['depth'],raw_exact=correct[-1],answer_trajectory=answers,state_trajectory=states,correct_trajectory=correct,first_correct=next((k+1 for k,b in enumerate(correct) if b),None),lost_correct=any(a and not b for a,b in zip(correct,correct[1:])),z_drift=[d[i] for d in drift],**c))
    return out


def train_arm(name,rows,dev,certs,aux,width,updates,batch,seed,guard,out):
    torch.manual_seed(seed); m=Student(width); opt=torch.optim.AdamW(m.parameters(),lr=3e-4); g=torch.Generator().manual_seed(seed+1)
    x=inputs(rows); a,zs=labels(rows,certs)
    if aux=='shuffle':
        zs=zs.clone()
        for d in range(1,gym.MAX_DEPTH+1):
            ix=torch.tensor([i for i,r in enumerate(rows) if r['depth']==d],dtype=torch.long)
            if len(ix)>1: zs[ix]=zs[ix.roll(1)].clone()
    checkpoints={0,1,10,25,50,100,updates}; arm=out/name; arm.mkdir(); n=sum(p.numel() for p in m.parameters()); start=time.monotonic()
    def checkpoint(step):
        file=arm/f'checkpoint-{step}.pt'; torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'rng':g.get_state(),'torch_rng':torch.get_rng_state(),'step':step},file)
        records=evaluate(m,dev,guard); gym.dump(arm/f'trace-{step}.json',records); gym.dump(arm/f'checkpoint-{step}.json',dict(sha256=gym.sha(file),params=n,exact=sum(r['raw_exact'] for r in records)/len(records),certified=sum(r['certificate'] for r in records)/len(records)))
        return records
    records=checkpoint(0)
    with (arm/'training.jsonl').open('x',encoding='utf-8') as log:
        for step in range(1,updates+1):
            guard(); ix=torch.randint(len(rows),(batch,),generator=g); xx=x[ix]; yy=zz=torch.zeros(batch,width); opt.zero_grad(); losses=[]; supervised=0
            for t in range(gym.MAX_DEPTH):
                yy,zz,yl,zl=m.visit(xx,yy,zz); l=F.cross_entropy(yl,a[ix]); target=zs[ix,t]; active=target!=-100
                if aux!='none' and active.any(): l=l+.5*F.cross_entropy(zl[active],target[active]); supervised+=int(active.sum())
                (l/gym.MAX_DEPTH).backward(); losses.append(float(l.detach())); yy,zz=yy.detach(),zz.detach(); guard()
            grad=float(nn.utils.clip_grad_norm_(m.parameters(),1.)); opt.step()
            if not torch.isfinite(torch.tensor(grad)): raise RuntimeError('nonfinite gradient')
            log.write(json.dumps(dict(step=step,loss=sum(losses)/len(losses),gradient_norm=grad,ids=[rows[i]['id'] for i in ix.tolist()],aux_labels=supervised,recursive_visits=batch*gym.MAX_DEPTH,elapsed=time.monotonic()-start))+'\n'); log.flush()
            if step in checkpoints: records=checkpoint(step)
    weights={k:gym.key(v.detach().flatten().tolist()) for k,v in m.state_dict().items()} if width<=64 else {k:__import__('hashlib').sha256(v.detach().numpy().tobytes()).hexdigest() for k,v in m.state_dict().items()}
    result=dict(name=name,params=n,rows=len(rows),worlds=len({r['world'] for r in rows}),updates=updates,seconds=time.monotonic()-start,exact=sum(r['raw_exact'] for r in records)/len(records),certified=sum(r['certificate'] for r in records)/len(records),weight_hash=gym.key(weights),cases=records)
    gym.dump(arm/'result.json',result); return result


def run(roster,harvest,out,width,updates,batch,seed,ram_mib,seconds):
    rows=json.loads(Path(roster).read_text()); good,repaired,fixture=gym.accepted(rows,harvest); manifest=json.loads(Path(harvest).with_suffix('.manifest.json').read_text())
    if manifest['roster_sha256']!=gym.sha(roster) or manifest['fixture']!=fixture: raise ValueError('harvest manifest mismatch')
    train=[r for r in rows if r['split']=='train']; dev=[r for r in rows if r['split']=='dev']; matched=[r for r in train if r['id'] in good]; repair=[r for r in matched if r['id'] in repaired]
    if not matched or not dev: raise ValueError('empty admitted cohort or dev')
    if not fixture and (len({r['world'] for r in matched})<4 or len({r['family'] for r in matched})<2): raise ValueError('insufficient admitted teacher coverage')
    if not 0<ram_mib<=5722 or seconds<=0 or width<16 or updates<1 or batch<1: raise ValueError('invalid resource settings')
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True); proc=psutil.Process(); baseline=proc.memory_info().rss; start=time.monotonic(); peak=0
    def guard():
        nonlocal peak
        rss=proc.memory_info().rss; peak=max(peak,rss)
        if rss-baseline>ram_mib*1024**2 or psutil.virtual_memory().available<2*1024**3: raise RuntimeError('host memory stop')
        if time.monotonic()-start>seconds: raise RuntimeError('deadline')
    out=Path(out); out.mkdir(exist_ok=False,parents=True); results={}
    arms=[('analytic_full',train,None,'none'),('analytic_matched',matched,None,'none'),('teacher_answer',matched,good,'none'),('analytic_trace',matched,None,'trace'),('teacher_trace',matched,good,'trace'),('shuffled_trace',matched,None,'shuffle')]
    if repair: arms.extend([('analytic_repair_matched',repair,None,'trace'),('teacher_repaired_trace',repair,good,'trace')])
    gym.dump(out/'config.json',dict(fixture=fixture,roster_sha256=gym.sha(roster),harvest_sha256=gym.sha(harvest),manifest_sha256=gym.sha(Path(harvest).with_suffix('.manifest.json')),width=width,updates=updates,batch=batch,seed=seed,ram_mib=ram_mib,seconds=seconds,admitted=len(matched),train=len(train),dev=len(dev),repaired=len(repair),arms=[a[0] for a in arms],canonical_collapse=sum(good[r['id']]==gym.solve(r) for r in matched),confirmation_authorized=False))
    try:
        for name,rs,certs,aux in arms:
            guard(); results[name]=train_arm(name,rs,dev,certs,aux,width,updates,batch,seed,guard,out)
    except BaseException as e:
        gym.dump(out/'failure.json',dict(error=str(e),finished=list(results))); raise
    paired={}
    for a,b in [('teacher_answer','analytic_matched'),('teacher_trace','analytic_trace'),('teacher_trace','shuffled_trace'),('teacher_trace','teacher_answer'),('analytic_matched','analytic_full'),('teacher_repaired_trace','analytic_repair_matched')]:
        if a not in results or b not in results: continue
        by={}
        for x,y in zip(results[a]['cases'],results[b]['cases']):
            if x['id']!=y['id']: raise ValueError('unpaired query')
            by.setdefault(x['world'],[]).append(int(x['raw_exact'])-int(y['raw_exact']))
        paired[a+'-vs-'+b]=dict(root_effects={k:sum(v)/len(v) for k,v in by.items()},mean=sum(sum(v)/len(v) for v in by.values())/len(by),weight_hash_equal=results[a]['weight_hash']==results[b]['weight_hash'])
    summary=dict(evidence='engineering_only' if fixture else 'development_only',scientific_units=0 if fixture else len({r['world'] for r in dev}),model_fit_seeds=1,confirmation_authorized=False,peak_rss=peak,wall_s=time.monotonic()-start,arms={k:{a:b for a,b in v.items() if a!='cases'} for k,v in results.items()},paired=paired,evalmath='not run; single fit seed, no sealed confirmation or calibrated shams')
    gym.dump(out/'summary.json',summary); print(json.dumps({k:v['exact'] for k,v in results.items()})); return summary


def main():
    p=argparse.ArgumentParser(); p.add_argument('--roster',required=True); p.add_argument('--harvest',required=True); p.add_argument('--out',required=True); p.add_argument('--width',type=int,default=32); p.add_argument('--updates',type=int,default=4); p.add_argument('--batch',type=int,default=4); p.add_argument('--seed',type=int,default=17); p.add_argument('--ram-mib',type=int,default=1536); p.add_argument('--seconds',type=int,default=900); a=p.parse_args(); run(a.roster,a.harvest,a.out,a.width,a.updates,a.batch,a.seed,a.ram_mib,a.seconds)


if __name__=='__main__': main()
