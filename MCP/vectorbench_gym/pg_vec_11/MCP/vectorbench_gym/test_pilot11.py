import numpy as np
from . import pilot11 as p
from .pilot08 import records,candidates

def test_gate_features_and_single_expert(monkeypatch):
    _,_,_,d,_=next(records(4401));a=candidates(d,d['z'][:len(d['terms']),0]**2);x=p.features(d);assert x.shape==(30,) and np.isfinite(x).all()
    f=dict(mean=np.zeros(30),scale=np.ones(30),coef=np.zeros(30),intercept=.03,threshold=.02,length=17)
    calls=[];models={'hard_17':'hard','pairwise_17':'pairwise'}
    def fake(model,d,a):calls.append(model);return np.arange(10)
    monkeypatch.setattr(p,'rank',fake)
    for arm,expected in [('learned','hard'),('length','pairwise'),('pairwise','pairwise'),('hard','hard')]:
        calls.clear();chosen,r=p.live(models,17,arm,d,a,f);assert chosen==expected and calls==[expected] and len(r)==10

def test_selection_clean_floor_and_ties():
    rows=[dict(terms=2,noise=0,ndcg={'hard':.4,'pairwise':.5}),dict(terms=8,noise=6,ndcg={'hard':.6,'pairwise':.5}),dict(terms=5,noise=3,ndcg={'hard':.5,'pairwise':.5})]
    v,_=p.select(rows,{},'length',(2,3,5,8,17));assert v==8

def test_protocol_disjoint():
    f=p.protocol();assert len(f['parents'])==4 and f['candidate_budget']==96 and f['reps']==2
    assert not(set(p.TRAIN)&set(p.DEV+p.AUDIT) or set(p.DEV)&set(p.AUDIT))
