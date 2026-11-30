"""SE07: two-stage admission with delayed confirmation and charged candidate buffer."""
import json,time,math,sys
from pathlib import Path
from statistics import NormalDist
import numpy as np
SEEDS=tuple(range(600,608)); WIDTHS=(32,64,128); REGIMES=('independent','correlated','shift')
T=4096; V=16; B=2; DELAY=8; CHECKS=(256,1024,2048,2304,3072,4096)
ARMS=('oracle','single_relaxed','single_strict','fused','confirm','confirm_robust','confirm_graded')
S1=NormalDist().inv_cdf(.99); S2=NormalDist().inv_cdf(.998); STRICT=NormalDist().inv_cdf(1-2e-5); RELAX=NormalDist().inv_cdf(.999); ROBUST=4.6; GRADE=3.8

def unit(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
def delta(S,k,v): return k[...,None]*(v-(k[...,None,:]@S)[...,0,:])[...,None,:]
def scores(rng,y,g,post):
    x=rng.standard_normal((len(y),2)); rho=.75 if g=='correlated' else 0.
    x[:,1]=rho*x[:,0]+np.sqrt(1-rho*rho)*x[:,1]; x+=4.5*y[:,None]
    if g=='shift': x+=post[:,None]*np.where(y[:,None],[-.5,-.5],[.4,1.])
    return x

def make(seed,d,g):
    rng=np.random.default_rng(seed); U=np.linalg.qr(rng.normal(size=(d,d)))[0]
    def hot(n,ph):
        c=U[:,ph*8:ph*8+8]; f=np.concatenate([U[:,:ph*8],U[:,ph*8+8:]],axis=1)
        return np.sqrt(.99)*unit(rng.normal(size=(n,d-8)))@f.T+.1*unit(rng.normal(size=(n,8)))@c.T
    hk=np.concatenate([hot(T//2,0),hot(T//2,1)]); hv=unit(rng.normal(size=(T,V))); ck=U[:,:16].T; cv=unit(rng.normal(size=(16,V)))
    insert={i*16:i for i in range(8)}|{T//2+i*16:8+i for i in range(8)}
    keys=[]; vals=[]; y=[]; post=[]; hi=[]; ci=[]
    for i in range(T):
        if i in insert:
            j=insert[i]; ci.append(len(y)); keys.append(ck[j]); vals.append(cv[j]); y.append(1); post.append(i>=T//2)
        hi.append(len(y)); keys.append(hk[i]); vals.append(hv[i]); y.append(0); post.append(i>=T//2)
    y=np.asarray(y,bool); post=np.asarray(post,bool); rng=np.random.default_rng(seed+100000); sc=scores(rng,y,g,post)
    read=(rng.standard_normal(len(y))+np.where(y,2.1,-2.1))>0
    return np.array(keys),np.array(vals),sc,read,y,np.array(hi),np.array(ci)

def run_root(seed,d,g):
    p=d//2; reserve=B*(p+V+3); q=d-p-math.ceil(reserve/V); cap=d*V*8; used=(p*V+q*V+reserve)*8; assert q>0 and used<=cap
    K,Z,sc,read,y,hi,ci=make(seed,d,g); kd=unit(K[:,:p]); kp=unit(K[:,p:p+q]); A=len(ARMS)
    D=np.zeros((A,p,V)); P=np.zeros((q,V)); queue=[]
    tp=np.zeros(A,int); fp=tp.copy(); cand=tp.copy(); calls=tp.copy(); over=tp.copy(); peak=tp.copy(); mass=np.zeros(A); fm=mass.copy(); rows=[]
    def commit(a,k,v,truth,w=1.):
        D[a][:]+=w*delta(D[a],k,v); tp[a]+=truth; fp[a]+=not truth; mass[a]+=w; fm[a]+=w*(not truth)
    h=0; nc=0
    for i in range(len(y)):
        P+=delta(P,kp[i],Z[i]) # every arm accepts every immediate plastic write
        # Candidate tuple stores due, original index, projected key, value; score arrives only at maturity.
        if queue and queue[0][0]==i:
            _,ix,key,val=queue.pop(0); s2=sc[ix,1]
            for a in range(4,7):
                calls[a]+=1
                if s2>(ROBUST if a==5 else S2): commit(a,key,val,y[ix],.25 if a==6 and s2<=GRADE else 1.)
        s1,s2=sc[i]; truth=y[i]
        for a,m in enumerate((truth,s1>RELAX,s1>STRICT,(s1+s2)/np.sqrt(2)>STRICT)):
            if m: commit(a,kd[i],Z[i],truth)
        calls[3]+=1 # synchronous fused comparator pays for second score on every event
        if s1>S1:
            cand[4:]+=1
            if len(queue)<B:
                queue.append((i+DELAY,i,kd[i].copy(),Z[i].copy())); peak[4:]=np.maximum(peak[4:],len(queue))
            else: over[4:]+=1
        if truth: nc+=1; continue
        h+=1
        if h not in CHECKS: continue
        cold=ci[:nc]; hot=hi[h-32:h]; qq=np.r_[cold,hot]; cc=np.r_[cold,hi[h-256:h]]; target=np.r_[np.arange(nc),np.arange(nc+224,nc+256)]
        rd=kd[qq]@D; rp=kp[qq]@P; rr=np.where(read[qq][None,:,None],rd,rp[None]); correct=(rr@Z[cc].T).argmax(-1)==target
        rt=np.concatenate([rd[:,:nc],np.broadcast_to(rp[None,nc:],(A,32,V))],axis=1); ct=(rt@Z[cc].T).argmax(-1)==target
        for a,arm in enumerate(ARMS):
            r=dict(width=d,regime=g,seed=seed,arm=arm,horizon=h,cold_n=nc,hot_n=h,tp=int(tp[a]),fp=int(fp[a]),candidate=int(cand[a]),confirmations=int(calls[a]),overflow=int(over[a]),peak_queue=int(peak[a]),pending=len(queue) if a>=4 else 0,durable_mass=float(mass[a]),false_mass=float(fm[a]),bytes=used,cap=cap,plastic_writes=h+nc)
            for part,sl in [('old',slice(0,8)),('new',slice(8,nc)),('recent',slice(nc,nc+32))]:
                r[part+'_n']=len(qq[sl]); r[part]=int(correct[a,sl].sum()); r[part+'_tag']=int(ct[a,sl].sum()); r[part+'_error']=float(np.linalg.norm(rr[a,sl]-Z[qq[sl]])/np.sqrt(len(qq[sl]))) if len(qq[sl]) else 0.
            rows.append(r)
    return rows

def summarize(rows):
    out=[]
    for g in REGIMES:
        for h in CHECKS:
            for a in ARMS:
                r=[x for x in rows if (x['regime'],x['horizon'],x['arm'])==(g,h,a)]; z={k:sum(x[k] for x in r) for k in ('tp','fp','cold_n','hot_n','candidate','confirmations','overflow','pending','durable_mass','false_mass')}
                z.update(regime=g,horizon=h,arm=a,precision=z['tp']/max(1,z['tp']+z['fp']),tpr=z['tp']/z['cold_n'],fpr=z['fp']/z['hot_n'],peak_queue=max(x['peak_queue'] for x in r))
                for part in ('old','new','recent'):
                    for suf in ('','_tag'): z[part+suf]=sum(x[part+suf] for x in r)/max(1,sum(x[part+'_n'] for x in r))
                out.append(z)
    return out

def stress():
    out=[]; rng=np.random.default_rng(776001)
    for g in REGIMES:
        for phase in (0,1):
            if g!='shift' and phase: continue
            for y0,n in ((0,1000000),(1,100000)):
                s1,s2=scores(rng,np.full(n,bool(y0)),g,np.full(n,bool(phase))).T
                for a,m in zip(ARMS[1:6],(s1>RELAX,s1>STRICT,(s1+s2)/np.sqrt(2)>STRICT,(s1>S1)&(s2>S2),(s1>S1)&(s2>ROBUST))): out.append(dict(regime=g,phase=phase,label=y0,n=n,arm=a,admit=int(m.sum())))
    return out

if __name__=='__main__':
    root=Path(__file__).parent
    if len(sys.argv)>1:
        g=sys.argv[1]; start=time.perf_counter(); rows=[r for d in WIDTHS for s in SEEDS for r in run_root(s,d,g)]; cost=time.perf_counter()-start
        (root/f'{g}.json').write_text(json.dumps(dict(rows=rows,seconds=cost),allow_nan=False)); print(g,len(rows),cost)
    else:
        results=[json.loads((root/f'{g}.json').read_text()) for g in REGIMES]; rows=[r for x in results for r in x['rows']]
        result=dict(config=dict(seeds=SEEDS,widths=WIDTHS,regimes=REGIMES,horizon=T,arms=ARMS,queue=B,delay=DELAY,stage1=S1,stage2=S2,robust=ROBUST,strict=STRICT,relaxed=RELAX),rows=rows,summary=summarize(rows),stress=stress(),costs=[dict(regime=g,seconds=x['seconds']) for g,x in zip(REGIMES,results)])
        (root/'admission_results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        for s in result['summary']:
            if s['horizon']==T: print(s)
