"""SE06: fixed-budget durable/plastic memory, synthetic independent intent cues."""
import json,time
from pathlib import Path
import numpy as np
SEEDS=tuple(range(500,508)); WIDTHS=(32,64,128); REGIMES=('stationary','shift'); T=4096; SHIFT=2048; V=16; R=8; CAL=1024
CHECKS=(256,1024,2048,2304,3072,4096)
ARMS=('single','fixed8','track8','dual_tag25','dual_tag50','dual_tag75','dual_learn001','dual_learn01','dual_shuffle','dual_err001','dual_err01','dual_err05')
def unit(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
def qr(x): return np.linalg.qr(x,mode='reduced')[0]
def cues(rng,y):
    y=np.asarray(y); return rng.normal(size=y.shape+(4,))+(2*y[...,None]-1)*np.array([1.8,.8,.45,0])
def fit_router():
    rng=np.random.default_rng(20261130); y=np.repeat([0,1],8192); x=cues(rng,y); w=np.zeros(4); a=0.
    for _ in range(120):
        e=1/(1+np.exp(-np.clip(x@w+a,-40,40)))-y; w-=.25*(x.T@e/len(y)+.001*w); a-=.25*e.mean()
    z=cues(rng,np.zeros(32768,int))@w+a
    return w,a,[float(np.quantile(z,1-p,method='higher')) for p in (.001,.01)]
def make(seed,d,g,w,a):
    rng=np.random.default_rng(seed); B=qr(rng.normal(size=(d,d)))
    def hot(n,phase):
        if g=='stationary': cold,free=B[:,:16],B[:,16:]
        elif phase==0: cold,free=B[:,:8],B[:,8:]
        else: cold,free=B[:,8:16],np.concatenate([B[:,:8],B[:,16:]],axis=1)
        return np.sqrt(.99)*unit(rng.normal(size=(n,free.shape[1])))@free.T+.1*unit(rng.normal(size=(n,cold.shape[1])))@cold.T
    cal=hot(CAL,0); k=np.concatenate([hot(SHIFT,0),hot(T-SHIFT,1)]); cv=unit(rng.normal(size=(16,V))); hv=unit(rng.normal(size=(T,V)))
    return B[:,:16].T,cv,cal,k,hv,*(cues(rng,np.full(n,c,int))@w+a for n,c in [(16,1),(T,0),(16,1),(T,0)]),rng.random(16),rng.random(T),rng.random(16),rng.random(T),qr(rng.normal(size=(d,R)))
def delta(S,k,v): return k[...,None]*(v-(k[...,None,:]@S)[...,0,:])[...,None,:]
def proj(k,Q): return unit(k-(Q@(Q.swapaxes(-1,-2)@k[...,None]))[...,0])
def update(Q,k,eta): return Q-eta*k[...,None]*(k[...,None,:]@Q)
def run():
    w,a,th=fit_router(); rows=[]; costs=[]
    for d in WIDTHS:
        for g in REGIMES:
            start=time.perf_counter(); N=len(SEEDS); A=len(ARMS)
            cold,cv,cal,k,v,wc,wh,rc,rh,uc,uh,sc,sh,Q0=[np.stack(x) for x in zip(*(make(s,d,g,w,a) for s in SEEDS))]
            m=d*V//(V+R); Q=qr(Q0[:,:m]);
            for i in range(CAL):
                Q=update(Q,unit(cal[:,i,:m]),.8)
                if (i+1)%32==0: Q=qr(Q)
            fixed=Q.copy(); track=Q.copy(); single=np.zeros((N,d,V)); shared=np.zeros((2,N,m,V)); splits=(d//4,d//2,3*d//4,*(d//2 for _ in range(6)))
            dual=[(np.zeros((N,p,V)),np.zeros((N,d-p,V))) for p in splits]; fp=np.zeros((A,N),int); fn=fp.copy(); dw=fp.copy(); nc=0
            def route(c,j):
                score=wc[:,j] if c else wh[:,j]; u=uc[:,j] if c else uh[:,j]; s=sc[:,j] if c else sh[:,j]
                return [np.full(N,c)]*3+[score>th[0],score>th[1],s<16/(T+16)]+[u>(.05 if c else 1-p) for p in (.001,.01,.05)]
            def write(key,val,c,j):
                nonlocal single,shared,nc
                single+=delta(single,key,val); z=unit(key[:,:m]); shared[0]+=delta(shared[0],z if c else proj(z,fixed),val); shared[1]+=delta(shared[1],z if c else proj(z,track),val); nc+=int(c)
                for ai,((D,P),p,mask) in enumerate(zip(dual,splits,route(c,j)),3):
                    kd=unit(key[:,:p]); kp=unit(key[:,p:]); D+=mask[:,None,None]*delta(D,kd,val); P+=(~mask)[:,None,None]*delta(P,kp,val)
                    fp[ai]+=mask & (not c); fn[ai]+=(~mask)&c; dw[ai]+=mask
            for j in range(8): write(cold[:,j],cv[:,j],True,j)
            for i in range(T):
                if i==SHIFT:
                    for j in range(8,16): write(cold[:,j],cv[:,j],True,j)
                write(k[:,i],v[:,i],False,i); track=qr(update(track,unit(k[:,i,:m]),.1))
                if i+1 not in CHECKS: continue
                keys=np.concatenate([cold[:,:nc],k[:,i-31:i+1]],axis=1); vals=np.concatenate([cv[:,:nc],v[:,i-31:i+1]],axis=1); cand=np.concatenate([cv[:,:nc],v[:,i-255:i+1]],axis=1); truth=np.r_[np.arange(nc),np.arange(nc+224,nc+256)]
                cue=np.concatenate([rc[:,:nc],rh[:,i-31:i+1]],axis=1)>0.; tag=np.arange(nc+32)<nc
                for ai,arm in enumerate(ARMS):
                    if ai==0: read=keys@single; reads=(read,read,read); norm=np.linalg.norm(single,axis=(1,2)); budget=d*V*8
                    elif ai<3:
                        read=unit(keys[:,:,:m])@shared[ai-1]; reads=(read,read,read); norm=np.linalg.norm(shared[ai-1],axis=(1,2)); budget=m*(V+R)*8
                    else:
                        D,P=dual[ai-3]; p=splits[ai-3]; rd=unit(keys[:,:,:p])@D; rp=unit(keys[:,:,p:])@P; reads=(rd+rp,np.where(cue[...,None],rd,rp),np.where(tag[None,:,None],rd,rp)); norm=np.sqrt(np.sum(D*D,axis=(1,2))+np.sum(P*P,axis=(1,2))); budget=d*V*8
                    corr=[(read@cand.swapaxes(-1,-2)).argmax(-1)==truth for read in reads]; err=np.linalg.norm(reads[0]-vals,axis=-1)
                    for j,s in enumerate(SEEDS):
                        row=dict(width=d,regime=g,seed=s,arm=arm,horizon=i+1,hot_writes=i+1,cold_writes=nc,fp=int(fp[ai,j]),fn=int(fn[ai,j]),durable_writes=int(dw[ai,j]),norm=float(norm[j]),budget_bytes=budget)
                        for part,sl in [('old',slice(0,8)),('new',slice(8,nc)),('hot',slice(nc,nc+32))]:
                            row[part+'_n']=len(truth[sl]); row[part+'_error']=float(np.mean(err[j,sl])) if len(truth[sl]) else 0.
                            for mode,co in zip(('blind','cue','tag'),corr): row[part+'_'+mode]=int(co[j,sl].sum())
                        rows.append(row)
            costs.append(dict(width=d,regime=g,seconds=time.perf_counter()-start)); print(costs[-1],flush=True)
    summary=[]
    for g in REGIMES:
        for h in CHECKS:
            for arm in ARMS:
                r=[x for x in rows if (x['regime'],x['horizon'],x['arm'])==(g,h,arm)]
                def acc(k,n): return sum(x[k] for x in r)/max(1,sum(x[n] for x in r))
                summary.append(dict(regime=g,horizon=h,arm=arm,**{f'{part}_{mode}':acc(f'{part}_{mode}',f'{part}_n') for part in ('old','new','hot') for mode in ('blind','cue','tag')},fpr=acc('fp','hot_writes'),fnr=acc('fn','cold_writes'),**{k:float(np.median([x[k] for x in r])) for k in ('old_error','new_error','hot_error','norm','budget_bytes','durable_writes')}))
    return dict(config=dict(seeds=SEEDS,widths=WIDTHS,regimes=REGIMES,arms=ARMS,horizon=T,shift=SHIFT,router=dict(w=w.tolist(),bias=float(a),thresholds=th),checks=CHECKS),rows=rows,summary=summary,costs=costs)
if __name__=='__main__':
    data=run(); Path(__file__).with_name('lane_results.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    for x in data['summary']:
        if x['horizon']==T: print(x)
