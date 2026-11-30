"""Exact pair checks, normalization oracle, float32 raw replay and paired analysis."""
from fractions import Fraction as F
from pathlib import Path
import json
import numpy as np
from matched import erase, streams, ARMS


def test_oracles():
    P=[[F(544,625),F(300,625)],[F(192,625),F(400,625)]]
    assert all(sum(P[i][j]*[3,2][j] for j in range(2))>=F(11,10)*[3,2][i] for i in range(2))
    rng=np.random.default_rng(77)
    for d in (2,8,32):
        for _ in range(100):
            k=rng.normal(size=d); k/=np.linalg.norm(k); b=rng.random(d); S=rng.normal(size=(d,5)); u=np.sqrt(b)*k
            asym=np.eye(d)-np.outer(k,b*k); sym=np.eye(d)-np.outer(u,u)
            assert np.allclose(erase(S,k,b,'asym'),asym@S)
            assert np.allclose(erase(S,k,b,'normalized'),asym@S/max(1,np.linalg.norm(asym,2)))
            assert np.allclose(erase(S,k,b,'sym'),sym@S)
            assert np.allclose(np.linalg.norm(sym@S)**2,np.linalg.norm(S)**2-(2-u@u)*np.linalg.norm(u@S)**2)
            assert np.linalg.norm(sym@S)<=np.linalg.norm(S)+1e-10
    return 300


def raw_replay():
    rows=[]
    for typ in (np.float32,np.float64):
        k,b,v=(x.astype(typ) for x in streams(100,32,64)); kk=np.zeros((2,32),dtype=typ); bb=np.zeros_like(kk)
        kk[0,:2]=[.6,.8]; kk[1,:2]=[.8,.6]; bb[0,0]=bb[1,1]=1
        for arm in ARMS:
            S=np.zeros((32,8),dtype=typ)
            for i in range(64): S=(erase(S,k[i],b[i],arm)+np.outer(k[i],v[i])).astype(typ)
            base=np.linalg.norm(S.astype(np.float64)); first=None
            with np.errstate(over='ignore',invalid='ignore',under='ignore'):
                for t in range(64,65536):
                    S=erase(S,kk[t%2],bb[t%2],arm).astype(typ)
                    if not np.all(np.isfinite(S)):
                        first=t+1; break
            ratio=float(np.linalg.norm(S.astype(np.float64)/base)) if first is None else None
            rows.append(dict(dtype=typ.__name__,arm=arm,first_nonfinite=first,final_ratio=ratio))
    return rows


def paired():
    data=json.loads(Path(__file__).with_name('matched_results.json').read_text())['retrieval']; mat={a:np.array([[next(r['correct']/r['n'] for r in data if r['arm']==a and r['seed']==s and r['width']==d) for d in (32,64,128)] for s in range(100,108)]) for a in ARMS}
    rng=np.random.default_rng(20261130); ix=rng.integers(0,8,size=(20000,8)); out={}
    for a in ARMS[1:]:
        dif=(mat[a]-mat['asym']).mean(axis=1); draws=dif[ix].mean(axis=1)
        out[a]=dict(delta_pp=float(100*dif.mean()),ci95_pp=(100*np.quantile(draws,[.025,.975])).tolist(),positive_seed_blocks=int(sum(dif>0)))
    return out


if __name__=='__main__':
    out=dict(oracle_cases=test_oracles(),raw_replay=raw_replay(),paired=paired())
    Path(__file__).with_name('regression_results.json').write_text(json.dumps(out,indent=2,allow_nan=False)); print(json.dumps(out,indent=2))
