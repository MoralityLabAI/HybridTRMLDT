import numpy as np
import torch
from .pilot06 import Index06, compact, gate_features, run06, compact_scale, score_stats
from .pilot05 import lexical05, graph05, run05
from .pilot04 import config, fast_graph_features
from .gym import world

def test_compact_reconstructs_dense_and_gate():
    torch.set_num_threads(1);w=world(2002);ix=Index06(w.docs)
    for q in w.queries:
        t,b,f,bi=lexical05(ix,q.text,True);c,s=graph05(ix,t,b);g,gi=fast_graph_features(b,c,s,bi)
        ids,b2,d,bi2,c2,s2=compact(ix,t);h,gi2=gate_features(ix,t,b2,d,bi2,c2,s2)
        assert np.array_equal(b[ids],b2) and np.array_equal(c[:,:,ids],c2) and np.array_equal(s[:,ids],s2)
        omit=np.setdiff1d(np.arange(len(w.docs)),ids); assert np.all(b[omit]==0) and np.all(c[:,:,omit]==0) and np.all(s[:,omit]==0)
        assert np.array_equal(bi,ids[bi2]) and np.array_equal(gi,ids[gi2]);np.testing.assert_allclose(h,np.r_[f,g],atol=1e-12,rtol=0)

def test_zero_ties_oov_and_long_guard():
    torch.set_num_threads(1);f,m,_,g=config();p=f['selection']['penalty'];ix=Index06(['rareterm']+['commonterm']*149)
    for text in ('unknownzz','rareterm','commonterm','rareterm commonterm'):
        a,b,c=run05(ix,text,m,g,p);x,y,z,_=run06(ix,text,m,g,p);assert np.array_equal(a,x) and (b,c)==(y,z)
    assert np.array_equal(compact_scale(np.ones(96),150),np.ones(96))
    ix=Index06(world(2003).docs);v=list(ix.vectorizer.vocabulary_)
    for q in (8,17):
        text=' '.join(v[:q]);r,a,t,_=run06(ix,text,m,g,p,'long_neural');assert len(r)==10 and a==(2 if q<=16 else 0) and t==q
