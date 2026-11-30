"""CPU-only past-key minor-component protection. Synthetic regime switch resets bank."""
import json,time
from pathlib import Path
import numpy as np
SEEDS=tuple(range(300,308)); WIDTHS=(32,64,128); RANKS=(2,4,8,16)
REGIMES=('static','switch'); T=4096; SWITCH=2048; CAL=1024; BLOCK=32; COLD=8; V=16
ARMS=('sym','scalar','oracle',*(f'fixed{r}' for r in RANKS),*(f'track{r}' for r in RANKS),'fast8','coldstart8')
CHECKS=(256,1024,2048,2304,3072,4096)
def unit(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
def qr(x): return np.linalg.qr(x,mode='reduced')[0]
def update(Q,k,eta): return Q-eta*k[...,None]*(k[:,None,:]@Q)
def make(seed,d,g):
    rng=np.random.default_rng(seed); B=[qr(rng.normal(size=(d,d))) for _ in range(2)]
    if g=='static': B[1]=B[0]
    def keys(b,n): return np.sqrt(.99)*unit(rng.normal(size=(n,d-8)))@b[:,8:].T+.1*unit(rng.normal(size=(n,8)))@b[:,:8].T
    cold=np.stack([b[:,:8].T for b in B]); cv=unit(rng.normal(size=(2,8,V)))
    return cold,cv,keys(B[0],CAL),np.concatenate([keys(b,SWITCH) for b in B]),rng.random((T,d)),unit(rng.normal(size=(T,V))),qr(rng.normal(size=(d,16)))
def project(x,Q): return x-(Q@(x[:,None,:]@Q).transpose(0,2,1))[:,:,0]
def run():
    rows=[]; costs=[]
    for d in WIDTHS:
        for g in REGIMES:
            start=time.perf_counter(); cold,cv,cal,k,b,v,Q=[np.stack(x) for x in zip(*(make(s,d,g) for s in SEEDS))]
            Q0=Q.copy(); t=time.perf_counter()
            for i in range(CAL):
                Q=update(Q,cal[:,i],.8)
                if (i+1)%BLOCK==0: Q=qr(Q)
            est=time.perf_counter()-t; fixed=Q.copy(); track=Q.copy(); fast=Q[:,:,:8].copy(); zero=Q0[:,:,:8].copy(); active=[track.copy(),fast.copy(),zero.copy()]; bank=0
            S=np.repeat((cold[:,0].transpose(0,2,1)@cv[:,0])[None],len(ARMS),axis=0)
            for i in range(T):
                if i==SWITCH and g=='switch':
                    bank=1; S=np.repeat((cold[:,1].transpose(0,2,1)@cv[:,1])[None],len(ARMS),axis=0)
                ck=cold[:,bank]; vv=cv[:,bank]; key=k[:,i]; u=np.sqrt(b[:,i])*key; c=np.sum(u*u,axis=-1); q=unit(u)
                dirs=np.repeat(q[None],len(ARMS),axis=0); writes=np.repeat(key[None],len(ARMS),axis=0); dirs[1]=key
                bases=[None,None,ck.transpose(0,2,1),*(fixed[:,:,:r] for r in RANKS),*(active[0][:,:,:r] for r in RANKS),active[1],active[2]]
                for a in range(2,len(ARMS)):
                    dirs[a]=unit(project(q,bases[a])); writes[a]=project(key,bases[a])
                S-=c[None,:,None,None]*dirs[...,None]*(dirs[:,:,None,:]@S); S+=writes[...,None]*v[:,i][None,:,None,:]
                t=time.perf_counter(); track=update(track,key,.1); fast=update(fast,key,.8); zero=update(zero,key,.1)
                if (i+1)%BLOCK==0:
                    track,fast,zero=qr(track),qr(fast),qr(zero); active=[track.copy(),fast.copy(),zero.copy()]
                est+=time.perf_counter()-t
                if i+1 not in CHECKS: continue
                candidates=np.concatenate([vv,v[:,i-255:i+1]],axis=1); reads=ck[None]@S; hot=k[:,i-31:i+1][None]@S
                cc=((reads@candidates[None].transpose(0,1,3,2)).argmax(-1)==np.arange(8)).sum(-1); hc=((hot@candidates[None].transpose(0,1,3,2)).argmax(-1)==np.arange(232,264)).sum(-1)
                err=np.linalg.norm(reads-vv[None],axis=(-1,-2))/np.sqrt(8); align=np.sum(reads*vv[None],axis=(-1,-2))/8
                for a,arm in enumerate(ARMS):
                    ov=np.sum((ck@bases[a])**2,axis=(1,2))/8 if bases[a] is not None else np.zeros(8)
                    for j,s in enumerate(SEEDS): rows.append(dict(width=d,regime=g,seed=s,arm=arm,horizon=i+1,cold=int(cc[a,j]),hot=int(hc[a,j]),error=float(err[a,j]),alignment=float(align[a,j]),coverage=float(ov[j]),state_norm=float(np.linalg.norm(S[a,j]))))
            costs.append(dict(width=d,regime=g,wall=time.perf_counter()-start,estimator=est)); print(costs[-1],flush=True)
    summary=[]
    for g in REGIMES:
        for h in CHECKS:
            for a in ARMS:
                r=[x for x in rows if (x['regime'],x['horizon'],x['arm'])==(g,h,a)]
                summary.append(dict(regime=g,horizon=h,arm=a,cold=sum(x['cold'] for x in r)/(8*len(r)),hot=sum(x['hot'] for x in r)/(32*len(r)),**{key:float(np.median([x[key] for x in r])) for key in ('error','alignment','coverage','state_norm')}))
    return dict(config=dict(seeds=SEEDS,widths=WIDTHS,ranks=RANKS,arms=ARMS,horizon=T,switch=SWITCH,calibration=CAL,block=BLOCK),rows=rows,summary=summary,costs=costs)
if __name__=='__main__':
    result=run(); Path(__file__).with_name('results.json').write_text(json.dumps(result,indent=2,allow_nan=False));
    for x in result['summary']:
        if x['horizon'] in (2048,2304,4096): print(x)
