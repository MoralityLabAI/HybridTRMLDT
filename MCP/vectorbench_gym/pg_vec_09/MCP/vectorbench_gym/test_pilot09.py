import json
import numpy as np
import torch
from .pilot09 import mix,pools,protocol,TRAIN,DEV,AUDIT,POOLS,NOISE
from .pilot08 import records,candidates,ROOT,rank_inputs,rankers

def test_balanced_mixed_schedule():
    assert not (set(TRAIN)&set(DEV+AUDIT) or set(DEV)&set(AUDIT))
    assert sum(mix(r,q,n)=='idf' for r in TRAIN for q in range(32) for n in NOISE)==384
    assert all(sum(mix(r,q,n)=='idf' for q in range(32))==16 for r in TRAIN for n in NOISE)

def test_candidate_pools_and_unchanged_inputs():
    f=json.loads((ROOT/'pg08/coverage/freeze.json').read_text())
    for i,q,n,d,y in records(3701):
        p=pools(d,f); assert tuple(p)==POOLS and np.array_equal(p['uniform'],candidates(d))
        for a in p.values():
            x,m,z=rank_inputs(d,a);assert len(set(a))==96 and x.shape==(3,96,16,4) and int(m.sum())==len(y) and np.array_equal(z,d['z'])
            assert np.array_equal(x[:,:,:len(y),3],np.broadcast_to(d['b'][a][None,:,None],(3,96,len(y))).astype(np.float32))

def test_parent_initialization_and_protocol():
    torch.set_num_threads(1);a,h=rankers();b,k=rankers();assert h==k==protocol()['parent_checkpoints']
    assert all(torch.equal(v,b[i].state_dict()[name]) for i,m in enumerate(a) for name,v in m.state_dict().items())
