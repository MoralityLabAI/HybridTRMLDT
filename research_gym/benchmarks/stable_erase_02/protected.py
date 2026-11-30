"""Protected-subspace follow-up. Last arm changes writes; other arms match."""
import json
from pathlib import Path
import numpy as np

ARMS=('symmetric','global_001','selective_01','selective_05','masked_projection','key_projection','scalar_key','protected_erase','protected_both')
SEEDS=tuple(range(200,208)); WIDTHS=(32,64,128)
REGIMES=('coordinate','rotated','leaky'); CHECKPOINTS=(256,1024,4096,8192)
COLD=8; VALUE=16

def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

def stream(seed,d,regime,n):
    rng=np.random.default_rng(seed)
    basis=np.eye(d) if regime=='coordinate' else np.linalg.qr(rng.normal(size=(d,d)))[0]
    cold=basis[:,:COLD].T; cv=unit(rng.normal(size=(COLD,VALUE)))
    k=unit(rng.normal(size=(n,d-COLD)))@basis[:,COLD:].T
    if regime=='leaky':
        k=np.sqrt(1-.1**2)*k+.1*(unit(rng.normal(size=(n,COLD)))@basis[:,:COLD].T)
    b=rng.uniform(0,1,size=(n,d)); v=unit(rng.normal(size=(n,VALUE)))
    return cold,cv,k,b,v

def run():
    rows=[]
    for d in WIDTHS:
        for regime in REGIMES:
            cold,cv,k,b,v=[np.stack(x) for x in zip(*(stream(s,d,regime,max(CHECKPOINTS)) for s in SEEDS))]
            u=np.sqrt(b)*k; c=np.sum(u*u,axis=-1); q=u/np.sqrt(c)[...,None]
            cold0=cold.transpose(0,2,1)@cv
            qt=unit(q-(q@cold.transpose(0,2,1))@cold)
            kt=k-(k@cold.transpose(0,2,1))@cold
            S=np.repeat(cold0[None],len(ARMS),axis=0)
            cross=np.mean(np.sum((q@cold.transpose(0,2,1))**2,axis=-1),axis=1)
            for i in range(max(CHECKPOINTS)):
                dirs=np.broadcast_to(q[:,i],(len(ARMS),len(SEEDS),d)).copy(); dirs[5]=dirs[6]=k[:,i]; dirs[7]=dirs[8]=qt[:,i]
                cc=c[:,i]
                strengths=np.stack((cc,cc,cc+.1*(1-cc),cc+.5*(1-cc),np.ones_like(cc),np.ones_like(cc),cc,cc,cc))
                read=np.einsum('asd,asdv->asv',dirs,S)
                S-=strengths[...,None,None]*dirs[...,None]*read[...,None,:]
                S[1]*=.99; S+=k[:,i,:,None]*v[:,i,None,:]
                S[8]+=(kt[:,i]-k[:,i])[:,:,None]*v[:,i,None,:]
                if i+1 not in CHECKPOINTS: continue
                hotk=k[:,i-31:i+1]; hotv=v[:,max(0,i-255):i+1]; candidates=np.concatenate([cv,hotv],axis=1)
                reads=cold[None]@S
                cold_score=reads@candidates[None].transpose(0,1,3,2)
                hot_score=(hotk[None]@S)@candidates[None].transpose(0,1,3,2)
                coldcorrect=(cold_score.argmax(-1)==np.arange(COLD)).sum(-1)
                hotcorrect=(hot_score.argmax(-1)==np.arange(candidates.shape[1]-32,candidates.shape[1])).sum(-1)
                alignment=np.sum(reads*cv[None],axis=-1).mean(-1)
                err=np.linalg.norm(reads-cv[None],axis=(-1,-2))/np.sqrt(COLD)
                gain=np.linalg.norm(reads,axis=(-1,-2))/np.sqrt(COLD)
                for ai,a in enumerate(ARMS):
                    for si,seed in enumerate(SEEDS):
                        rows.append(dict(width=d,regime=regime,seed=seed,arm=a,horizon=i+1,cold_correct=int(coldcorrect[ai,si]),cold_n=COLD,hot_correct=int(hotcorrect[ai,si]),hot_n=32,cold_alignment=float(alignment[ai,si]),cold_relative_error=float(err[ai,si]),cold_read_norm_ratio=float(gain[ai,si]),state_norm=float(np.linalg.norm(S[ai,si])),erase_direction_cold_overlap=float(cross[si])))
    return rows

def summarize(rows):
    out=[]
    for regime in REGIMES:
        for h in CHECKPOINTS:
            for arm in ARMS:
                r=[x for x in rows if (x['regime'],x['arm'],x['horizon'])==(regime,arm,h)]
                row=dict(regime=regime,horizon=h,arm=arm,cold_acc=sum(x['cold_correct'] for x in r)/sum(x['cold_n'] for x in r),hot_acc=sum(x['hot_correct'] for x in r)/sum(x['hot_n'] for x in r))
                row.update({key:float(np.median([x[key] for x in r])) for key in ('cold_alignment','cold_relative_error','cold_read_norm_ratio','state_norm','erase_direction_cold_overlap')})
                out.append(row)
    return out

if __name__=='__main__':
    rows=run(); summary=summarize(rows)
    out=dict(config=dict(seeds=SEEDS,widths=WIDTHS,regimes=REGIMES,horizons=CHECKPOINTS,arms=ARMS),rows=rows,summary=summary)
    Path(__file__).with_name('protected_results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    for r in summary:
        if r['horizon']==8192:
            print(r['regime'],r['arm'],f"cold={r['cold_acc']:.4f} hot={r['hot_acc']:.4f} alignment={r['cold_alignment']:.5g} error={r['cold_relative_error']:.4g} overlap={r['erase_direction_cold_overlap']:.5g}")
