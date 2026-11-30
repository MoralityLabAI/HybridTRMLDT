"""STABLE-ERASE-02: matched additive writes and 64-write replay. NumPy only."""
import json
from pathlib import Path
import numpy as np
ARMS=('asym','sym','normalized','projection','sym_decay')
WIDTHS=(32,64,128)
SEEDS=range(100,108)

def erase(S,k,b,arm):
    u=np.sqrt(b)*k; a=b*k
    l,r=(k,a) if arm in ('asym','normalized') else (u,u)
    if arm=='projection': l=r=k
    out=S-l[..., :,None]*np.einsum('...d,...dv->...v',r,S)[...,None,:]
    if arm=='normalized':
        c=np.sum(k*a,axis=-1); tr=2-2*c+np.sum(a*a,axis=-1); det=(1-c)**2
        sigma=np.sqrt(np.maximum(1,(tr+np.sqrt(np.maximum(0,tr*tr-4*det)))/2))
        out=out/sigma[...,None,None]
    if arm=='sym_decay': out=.99*out
    return out

def streams(seed,d,n):
    rng=np.random.default_rng(seed)
    k=rng.normal(size=(n,d)); k/=np.linalg.norm(k,axis=1,keepdims=True)
    b=rng.uniform(0,1,k.shape)
    v=rng.normal(size=(n,8)); v/=np.linalg.norm(v,axis=1,keepdims=True)
    return k,b,v

def power_log(P,S,n):
    R=P.copy(); Y=S.copy(); ps=0.; ys=0.
    while n:
        if n&1:
            Y=R@Y; z=np.linalg.norm(Y); Y/=z; ys+=ps+np.log10(z)
        n>>=1
        if n:
            R=R@R; z=np.linalg.norm(R); R/=z; ps=2*ps+np.log10(z)
    return ys

def run():
    data={x:[] for x in ('retrieval','random_replay','planted_replay')}
    for d in WIDTHS:
        k,b,v=[np.stack(x) for x in zip(*(streams(s,d,8192) for s in SEEDS))]
        kk=np.zeros((2,d)); bb=np.zeros((2,d)); kk[0,:2]=[.6,.8]; kk[1,:2]=[.8,.6]; bb[0,0]=1; bb[1,1]=1
        for arm in ARMS:
            S=np.zeros((8,d,8))
            for i in range(256):
                S=erase(S,k[:,i],b[:,i],arm)+k[:,i,:,None]*v[:,i,None,:]
                if i==63: warm=S.copy()
            scores=(k[:,224:256]@S)@v[:,:256].transpose(0,2,1)
            counts=np.sum(np.argmax(scores,axis=-1)==np.arange(224,256),axis=-1)
            for j,s in enumerate(SEEDS):
                data['retrieval'].append(dict(width=d,seed=s,arm=arm,correct=int(counts[j]),n=32,norm=float(np.linalg.norm(S[j]))))
            norm=np.linalg.norm(warm,axis=(1,2)); S=warm/norm[:,None,None]; scale=np.zeros(8)
            for i in range(64,8192):
                S=erase(S,k[:,i],b[:,i],arm); z=np.linalg.norm(S,axis=(1,2)); S/=z[:,None,None]; scale+=np.log10(z)
                if i+1 in (1024,8192):
                    for j,s in enumerate(SEEDS): data['random_replay'].append(dict(width=d,seed=s,arm=arm,horizon=i+1,log10_ratio=float(scale[j])))
            P=erase(np.eye(d),kk[1],bb[1],arm)@erase(np.eye(d),kk[0],bb[0],arm)
            for j,s in enumerate(SEEDS):
                for h in (1024,8192,65536):
                    z=power_log(P,warm[j]/norm[j],(h-64)//2)
                    data['planted_replay'].append(dict(width=d,seed=s,arm=arm,horizon=h,log10_ratio=float(z)))
    return data

def summary(data):
    for a in ARMS:
        r=[x for x in data['retrieval'] if x['arm']==a]
        q=[x['log10_ratio'] for x in data['random_replay'] if x['arm']==a and x['horizon']==8192]
        p=[x['log10_ratio'] for x in data['planted_replay'] if x['arm']==a and x['horizon']==65536]
        print(a,sum(x['correct'] for x in r),sum(x['n'] for x in r),np.median(q),np.median(p),max(p))

if __name__=='__main__':
    data=run(); Path(__file__).with_name('matched_results.json').write_text(json.dumps(data,indent=2,allow_nan=False)); summary(data)
