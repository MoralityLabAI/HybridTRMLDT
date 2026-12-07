import json
import numpy as np
import pytest
import torch
from .gym import world
from .pilot06 import Index06
from .pilot12 import invoke,convert_scifact,sha
from .pilot04 import load_beir
from pg12.episode import Episode,dispatch,cost

def test_scifact_conversion_and_split(tmp_path):
    src=tmp_path/'src';src.mkdir();out=tmp_path/'out'
    (src/'corpus.jsonl').write_text(''.join(json.dumps(dict(doc_id=i,title='doc',abstract=['text']))+'\n' for i in range(96)))
    rows=[dict(id=1,claim='claim',evidence={'0':[dict(label='SUPPORT',sentences=[0])],'1':[dict(label='CONTRADICT',sentences=[0])]},cited_doc_ids=[0,1,2]),dict(id=2,claim='other',evidence={},cited_doc_ids=[2])]
    (src/'claims_dev.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));(src/'claims_test.jsonl').write_text('INVALID TEST MUST NOT READ')
    convert_scifact(src,out);docs,qs=load_beir(out,'dev',1000,100);assert len(docs)==96 and len(qs)==1 and qs[0][2]=={0:1,1:1}
    p=json.loads((out/'provenance.json').read_text());assert p['excluded_no_positive']==1 and p['positive_pairs']==2 and all(sha(out/k)==v for k,v in p['converted_sha256'].items())

def test_fallback_contract():
    torch.set_num_threads(1);w=world(4501);ix=Index06(w.docs);v=ix.vectorizer.get_feature_names_out()
    for text,mode in [('zzunknownword','oov'),(' '.join(v[:17]),'length')]:
        b,_,_=invoke(ix,text,'bm25',{});r,p,m=invoke(ix,text,'pairwise_17',{});assert np.array_equal(r,b) and p is None and m==mode
    r,p,m=invoke(ix,' '.join(v[:17]),'graph',{});assert len(r)==10 and p is None and m=='graph'
    b,_,_=invoke(ix,' '.join(v[:33]),'bm25',{});r,p,m=invoke(ix,' '.join(v[:33]),'graph',{});assert np.array_equal(r,b) and p is None and m=='length'

def test_budget_and_one_shot(monkeypatch):
    e=Episode(dict(train=[1],dev=[2],hidden=[3],budget=320));calls=[]
    def fake(lane,policies):calls.append((lane,len(policies)));return [.1]*len(policies)
    monkeypatch.setattr(e,'evaluate_many',fake)
    with pytest.raises(ValueError):e.submit('blend')
    r=e.fit('blend');assert e.spent==192 and r['policy']['alpha']==0
    assert e.fit('blend')==r and len(calls)==1
    e.evaluate('blend');assert e.spent==256; e.evaluate('blend');assert len(calls)==2
    with pytest.raises(ValueError):e.fit('blendX')
    with pytest.raises(ValueError):e.fit('bm25')
    assert e.spent==256
    assert e.submit('blend')['score']==.1 and e.spent==320 and e.closed and calls==[('train',5),('dev',1),('hidden',1)]
    with pytest.raises(ValueError):e.submit('blend')
    assert len(calls)==3 and 'roots' not in e.receipt()

def test_overspend_and_schema(monkeypatch):
    e=Episode(dict(train=[1],dev=[2],hidden=[3],budget=63));monkeypatch.setattr(e,'evaluate_many',lambda *_:pytest.fail('must reject before scoring'))
    r=dispatch(e,'tools/call',dict(name='fit',arguments=dict(family='bm25')));assert r['isError'] and e.spent==0
    with pytest.raises(ValueError):dispatch(e,'tools/call',dict(name='fit',arguments=dict(family='bm25',hidden=3)))
    with pytest.raises(ValueError):Episode(dict(train=[1],dev=[2],hidden=[1],budget=500))
    e=Episode(dict(train=[1],dev=[2],hidden=[3],budget=191));monkeypatch.setattr(e,'evaluate_many',lambda *_:pytest.fail('must reserve dev and submit'))
    with pytest.raises(ValueError):e.fit('bm25')
    assert e.spent==0
