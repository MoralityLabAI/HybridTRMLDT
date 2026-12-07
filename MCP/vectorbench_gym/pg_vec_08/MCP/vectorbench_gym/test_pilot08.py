import numpy as np
import torch
from .gym import world
from .pilot06 import Index06
from .pilot07 import features
from .pilot08 import query,candidates,rank_inputs,records,predict

def test_uniform_candidate_input_parity():
    w=world(3301);ix=Index06(w.docs)
    for q in w.queries:
        d=query(ix,q.text);a=candidates(d);t,x,m,z,ids,_,_=features(ix,q.text)
        xx,mm,zz=rank_inputs(d,a)
        assert np.array_equal(d['ids'][a],ids) and np.array_equal(xx,x) and np.array_equal(mm,m) and np.array_equal(zz,z)
        assert np.array_equal(a,candidates(d,np.ones(len(t))))

def test_oracle_and_rerank_contract():
    for i,q,n,d,y in records(3302):
        a=candidates(d,y);x,m,z=rank_inputs(d,a)
        assert len(a)==len(set(a))==96 and x.shape==(3,96,16,4) and m.sum()==len(y) and (y==0).sum()==n
        assert np.array_equal(z,d['z'])

def test_logit_prediction():
    f=np.array([[0.,1.],[1.,0.]])
    p=predict(f,dict(mean=[0.,0.],scale=[1.,1.],coef=[2.,-2.],intercept=0.))
    assert 0<p[0]<.5<p[1]<1
