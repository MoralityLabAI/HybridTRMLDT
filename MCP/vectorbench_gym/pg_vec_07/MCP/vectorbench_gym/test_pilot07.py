import numpy as np
import pytest
import torch
from .gym import world
from .pilot04 import config
from .pilot06 import Index06
from .pilot07 import VariableRanker,features
from .dispatch07 import choose,estimate,corpus
from .maskfix07 import MaskSafeRanker

@pytest.mark.parametrize("ranker",[pytest.param(VariableRanker,marks=pytest.mark.xfail(strict=True,reason="frozen prior reads slot zero even if padded")),MaskSafeRanker])
def test_query_gate_permutation_and_padding(ranker):
    torch.set_num_threads(1);torch.manual_seed(17);w=world(2901);ix=Index06(w.docs);q=w.queries[0].text;terms,x,m,z,ids,b,g=features(ix,q);model=ranker().eval();tx=torch.from_numpy(x[None]);tm=torch.from_numpy(m[None]);tz=torch.from_numpy(z[None]);r=torch.randperm(len(m))
    with torch.no_grad():
        a,l=model(tx,tm,tz);b,k=model(tx[:,:,:,r],tm[:,r],tz[:,r]);n=int(tm.sum());c,h=model(tx[:,:,:,:n],tm[:,:n],tz[:,:n])
    torch.testing.assert_close(a,b,rtol=0,atol=2e-6);torch.testing.assert_close(l[:,r],k,rtol=0,atol=2e-6);torch.testing.assert_close(a,c,rtol=0,atol=2e-6)
    assert len(ids)==96 and len(set(ids))==96

def test_auxiliary_gradient_and_matched_shape():
    torch.set_num_threads(1);torch.manual_seed(17);a=VariableRanker();torch.manual_seed(17);b=VariableRanker();assert all(torch.equal(a.state_dict()[k],b.state_dict()[k]) for k in a.state_dict());assert sum(x.numel() for x in a.parameters())==906
    x=torch.rand(2,3,96,8,4);m=torch.ones(2,8,dtype=torch.bool);z=torch.rand(2,8,8);s,l=a(x,m,z);loss=-s.log_softmax(-1)[:,0].mean()+.5*torch.nn.functional.binary_cross_entropy_with_logits(l,torch.zeros_like(l));loss.backward();assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in a.parameters());assert a.term_gate[-1].weight.grad.abs().sum()>0

def test_dispatch_contract():
    assert choose(('size',10000,1.),1008)=='dense' and choose(('size',10000,1.),10000)=='compact'
    assert choose(('density',1008,.5),10000,.6)=='dense' and choose(('density',1008,.5),10000,.2)=='compact'
    docs,qs=corpus(2902,1200,True);ix=Index06(docs);assert len(qs)==6 and all(0<=estimate(ix,q[1])<=1 for q in qs)


def test_mask_safe_single_term():
    torch.set_num_threads(1);m=MaskSafeRanker().eval();x=torch.rand(1,3,96,1,4);mask=torch.ones(1,1,dtype=torch.bool);z=torch.rand(1,1,8);s,l=m(x,mask,z);assert s.shape==(1,96) and torch.isfinite(s).all()
