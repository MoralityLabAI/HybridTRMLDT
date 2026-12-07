"""Regression checks for the PG13 diagnostic, against an authorized PG12 extraction."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from diagnose import components, query_probe, summarize, synthetic

WORK = Path(os.environ['PG13_WORK']).resolve()
sys.path.insert(0,str(WORK))
from MCP.vectorbench_gym.pilot11 import experts
from MCP.vectorbench_gym.pilot04 import load_beir
from MCP.vectorbench_gym.pilot06 import Index06
from MCP.vectorbench_gym.pilot08 import query, candidates, rank_inputs
from MCP.vectorbench_gym.gym import world
from MCP.vectorbench_gym.pilot12 import invoke


def models():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return {k:v for k,v in experts().items() if k.startswith('pairwise_')}


def test_parent_fixture_exact_rank_and_pool_parity():
    m=models(); docs,qs=load_beir(WORK/'smoke/natural_fixture','test',1000,100)
    ix=Index06(docs); archived=json.loads((WORK/'pg12/fixture.json').read_text())
    expected={(str(r['qi']),r['arm']):r for r in archived['rows']}
    for qi,text,g,_ in qs:
        ref={arm:expected[str(qi),arm] for arm in ('bm25','graph',*m)}
        r=query_probe(ix,text,g,m,ref)
        assert all(v==1 for v in r['parity'].values())
        assert r['scores']['bm25']==ref['bm25']['ndcg']
    assert len(qs)==4


def test_saturation_and_training_query_parity():
    m=models(); w=world(3801); ix=Index06(w.docs);rows=[]
    for q in w.queries:
        expected={}
        for arm in ('bm25','graph',*m):
            r,p,_=invoke(ix,q.text,arm,m)
            expected[arm]=dict(rank=r.tolist(),pool=None if p is None else p.tolist())
        r=query_probe(ix,q.text,q.grades,m,expected);rows.append(r)
        assert all(v==1 for v in r['parity'].values())
        assert r['features']['bm_top10_in_pool']==1
    s=summarize(rows);assert s['features']['saturated_condition_rank_match']['mean']==1
    assert s['features']['saturated_condition_rank_match']['n']>0


def test_single_term_decomposition():
    m=models(); w=world(3802); ix=Index06(w.docs);text=w.queries[0].text.split()[0]
    d=query(ix,text);a=candidates(d,d['z'][:1,0]**2);x,mask,z=rank_inputs(d,a)
    for model in m.values():
        full,prior,read,weights,raw=components(model,x,mask,z)
        assert full.shape==(96,) and weights.shape==(1,)
        assert np.array_equal(full,prior+read) and np.isfinite(raw).all()
