import numpy as np
import torch
from .pilot05 import *
from .pilot04 import fast_neural
from .gym import world

def test_exact_channel_and_lexical_parity():
    torch.set_num_threads(1); f,m,_,g=config(); p=f['selection']['penalty']
    for root in (1701,1702):
        w=world(root); ix=Index05(w.docs,cache_mib=.1)
        for q in w.queries:
            terms,b,ff=lexical(ix,q.text,True); t,z,gf,bi=lexical05(ix,q.text,True)
            assert np.array_equal(terms,t) and np.allclose(b,z,rtol=0,atol=1e-14) and np.allclose(ff,gf,rtol=0,atol=1e-14)
            c,s=graph(ix,terms,b); d,v=graph05(ix,t,z,True); assert np.array_equal(c,d) and np.allclose(s,v,rtol=0,atol=1e-14)
            assert np.array_equal(fast_neural(m,ix,terms,b,c,s,topk(b),topk(s[2])),neural05(m,ix,t,z,d,v,bi,topk(v[2])))
            a,act,n=run04(ix,q.text,m,g,p,'router04'); r,bc,nt=run05(ix,q.text,m,g,p,True); assert np.array_equal(a,r) and (act,n)==(bc,nt)
            assert ix.used<=ix.limit

def test_cache_and_eviction():
    ix=Index05(world(1703).docs,cache_mib=.05); ix.clear(); a=ix.channel_trace(0,True); b=ix.channel_trace(0,True); assert a is b and ix.hits==1 and ix.misses==1
    for i in range(1,12): ix.channel_trace(i,True); assert ix.used<=ix.limit
    assert np.array_equal(a,ix.channel_trace(0,True)); ix.clear(); assert ix.used==ix.hits==ix.misses==0 and not ix.cache
    ix.channel_trace(0,False); assert ix.hits==ix.misses==0 and not ix.cache

def test_oov_long_queries():
    torch.set_num_threads(1); f,m,_,g=config(); ix=Index05(world(1704).docs); p=f['selection']['penalty']
    for text in ('zzunknownzz',' '.join(list(ix.vectorizer.vocabulary_)[:8])):
        a,act,n=run04(ix,text,m,g,p,'router04'); b,bc,nt=run05(ix,text,m,g,p,True); assert np.array_equal(a,b) and (act,n)==(bc,nt)==(0,n)
