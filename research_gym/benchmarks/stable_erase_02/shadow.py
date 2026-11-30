"""CPU-only past-key minor-component protection. Synthetic regime switch resets bank."""
import json,time
from pathlib import Path
import numpy as np
SEEDS=tuple(range(400,408)); WIDTHS=(32,64,128); RANKS=(2,4,8,16)
REGIMES=('static','switch_new','switch_old'); T=4096; SWITCH=2048; CAL=1024; BLOCK=32; COLD=8; V=16
ARMS=('sym','fixed8','track8','budget025','budget1','budget4','quarantine1','quarantine_free','oracle')
CAPS={3:.25,4:1.,5:4.,6:1.}
def obs(Q,S): return Q@(Q.swapaxes(-1,-2)@S)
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
            Q=Q[:,:,:8].copy()
            for i in range(CAL):
                Q=update(Q,cal[:,i],.8)
                if (i+1)%BLOCK==0: Q=qr(Q)
            A=len(ARMS); N=len(SEEDS); bank=0
            S0=cold[:,0].transpose(0,2,1)@cv[:,0]; S=np.repeat(S0[None],A,axis=0); scale=np.linalg.norm(S0,axis=(-1,-2)); Qs=np.repeat(Q[None],A,axis=0); Qs[-1]=cold[:,0].transpose(0,2,1)
            shadow=Q.copy(); spent=np.zeros((A,N)); changes=np.zeros((A,N),int); skip=np.zeros((A,N),int); frozen=np.zeros((A,N),bool); detects=np.zeros((A,N),int); streak=np.zeros((A,N),int); rejected=np.zeros((A,N),int); peak=np.zeros((A,N)); first=np.full((A,N),-1,int)
            for i in range(T):
                if i==SWITCH and g=='switch_new':
                    bank=1; S=np.repeat((cold[:,1].transpose(0,2,1)@cv[:,1])[None],A,axis=0); Qs[-1]=cold[:,1].transpose(0,2,1)
                ck=cold[:,bank]; vv=cv[:,bank]; key=k[:,i]; u=np.sqrt(b[:,i])*key; c=np.sum(u*u,axis=-1); q=unit(u)
                dirs=np.repeat(q[None],A,axis=0); writes=np.repeat(key[None],A,axis=0); dirs[1:]=unit(dirs[1:]-obs(Qs[1:],dirs[1:,...,None])[...,0]); writes[1:]-=obs(Qs[1:],writes[1:,...,None])[...,0]
                delta=-c[None,:,None,None]*dirs[...,None]*(dirs[:,:,None,:]@S)+writes[...,None]*v[:,i][None,:,None,:]
                peak[1:]=np.maximum(peak[1:],np.linalg.norm(obs(Qs[1:],delta[1:]),axis=(-1,-2)))
                S+=np.where(frozen[...,None,None],0.,delta); skip+=frozen; shadow=update(shadow,key,.1)
                if (i+1)%BLOCK==0:
                    shadow=qr(shadow); block=k[:,i+1-BLOCK:i+1]; se=np.mean(np.sum((block@shadow)**2,axis=-1),axis=-1)
                    for a in range(2,A-1):
                        active=Qs[a]; ae=np.mean(np.sum((block@active)**2,axis=-1),axis=-1); cost=np.linalg.norm(obs(shadow,S[a])-obs(active,S[a]),axis=(-1,-2))/scale
                        if a==2: admit=np.ones(N,bool)
                        else:
                            good=(se<.8*ae)&(se<.035)
                            if a in (6,7):
                                alert=(ae>.05)&~frozen[a]; detects[a]+=alert; frozen[a]|=alert; post=alert&(i>=SWITCH)&(first[a]<0); first[a,post]=i+1-SWITCH
                                streak[a]=np.where(frozen[a]&(se<.035),streak[a]+1,0); good&=(~frozen[a])|(streak[a]>=2)
                            admit=good&(spent[a]+cost<=CAPS.get(a,np.inf)+1e-12); rejected[a]+=good&~admit
                        spent[a]+=np.where(admit,cost,0.); changes[a]+=admit; Qs[a]=np.where(admit[:,None,None],shadow,active)
                        if a in (6,7): frozen[a]&=~admit; streak[a]=np.where(admit,0,streak[a])
                if i+1 not in CHECKS: continue
                cand=np.concatenate([vv,v[:,i-255:i+1]],axis=1); reads=ck[None]@S; hot=k[:,i-31:i+1][None]@S
                cc=((reads@cand[None].swapaxes(-1,-2)).argmax(-1)==np.arange(8)).sum(-1); hc=((hot@cand[None].swapaxes(-1,-2)).argmax(-1)==np.arange(232,264)).sum(-1)
                err=np.linalg.norm(reads-vv[None],axis=(-1,-2))/np.sqrt(8); align=np.sum(reads*vv[None],axis=(-1,-2))/8; overlap=np.sum((ck[None]@Qs)**2,axis=(-1,-2))/8; overlap[0]=0.
                for a,arm in enumerate(ARMS):
                    for j,s in enumerate(SEEDS): rows.append(dict(width=d,regime=g,seed=s,arm=arm,horizon=i+1,cold=int(cc[a,j]),hot=int(hc[a,j]),error=float(err[a,j]),alignment=float(align[a,j]),coverage=float(overlap[a,j]),drift=float(spent[a,j]),promotions=int(changes[a,j]),skipped=int(skip[a,j]),detected=int(detects[a,j]),first_post_alert=int(first[a,j]),rejected=int(rejected[a,j]),projection_residual=float(peak[a,j]),quarantined=bool(frozen[a,j])))
            costs.append(dict(width=d,regime=g,wall=time.perf_counter()-start)); print(costs[-1],flush=True)
    summary=[]
    for g in REGIMES:
        for h in CHECKS:
            for arm in ARMS:
                r=[x for x in rows if (x['regime'],x['horizon'],x['arm'])==(g,h,arm)]
                summary.append(dict(regime=g,horizon=h,arm=arm,cold=sum(x['cold'] for x in r)/(8*len(r)),hot=sum(x['hot'] for x in r)/(32*len(r)),quarantined=sum(x['quarantined'] for x in r),**{key:float(np.median([x[key] for x in r])) for key in ('error','alignment','coverage','drift','promotions','skipped','detected','rejected','projection_residual')}))
    return dict(config=dict(seeds=SEEDS,widths=WIDTHS,regimes=REGIMES,arms=ARMS,horizon=T,shift=SWITCH,calibration=CAL,block=BLOCK,caps=CAPS),rows=rows,summary=summary,costs=costs)
if __name__=='__main__':
    result=run(); Path(__file__).with_name('shadow_results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    for x in result['summary']:
        if x['horizon']==T: print(x)
