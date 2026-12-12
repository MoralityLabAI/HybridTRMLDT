import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
try:
    from pockettl0n import Index, build, rpc, size, wire
except ImportError:
    from MCP.PocketTl0n.pockettl0n import Index, build, rpc, size, wire


class Pilot(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'index.db'
        self.rows=[dict(source='report',revision='abc',ordinal=0,text='alpha failed 12 cases'),
                   dict(source='report',revision='def',ordinal=0,text='alpha passed 12 cases'),
                   dict(source='paper',revision='ghi',ordinal=1,text='unicode '+ '界'*500)]
        self.stats=build(self.path,self.rows); self.idx=Index(self.path); self.addCleanup(self.idx.db.close)

    def test_revision_binding(self):
        p=self.idx.search(self.idx.snapshot,'alpha')
        self.assertEqual({e['revision'] for e in p['evidence']},{'abc','def'})
        for e in p['evidence']:
            self.assertEqual(self.idx.read(self.idx.snapshot,e['id'])['evidence'],e)

    def test_snapshot(self):
        for fn,args in [(self.idx.search,('wrong','alpha')),(self.idx.read,('wrong','a'))]:
            with self.assertRaises(ValueError): fn(*args)

    def test_unicode_budget(self):
        for b in (256,512,1900,400000):
            p=self.idx.search(self.idx.snapshot,'unicode',b)
            self.assertLessEqual(size(p),b)
        self.assertTrue(self.idx.search(self.idx.snapshot,'unicode',256)['truncated'])
        self.assertEqual(len(self.idx.search(self.idx.snapshot,'unicode',400000)['evidence']),1)

    def test_limit(self):
        p=self.idx.search(self.idx.snapshot,'alpha',16000,1)
        self.assertEqual(len(p['evidence']),1); self.assertTrue(p['truncated'])

    def test_fts_literal(self):
        self.assertEqual(len(self.idx.search(self.idx.snapshot,'alpha" OR *') ['evidence']),2)
        self.assertEqual(self.idx.search(self.idx.snapshot,'***')['evidence'],[])

    def test_no_overwrite_and_readonly(self):
        with self.assertRaises(FileExistsError): build(self.path,self.rows)
        with self.assertRaises(sqlite3.OperationalError): self.idx.db.execute('DELETE FROM chunks')

    def test_duplicate_rollback(self):
        p=Path(self.temp.name)/'bad.db'
        with self.assertRaises(sqlite3.IntegrityError): build(p,[self.rows[0]]*2)
        self.assertFalse(p.exists())

    def test_replay(self):
        p=Path(self.temp.name)/'second.db'
        self.assertEqual(build(p,self.rows),self.stats)
        self.assertEqual(self.idx.status(),self.stats)

    def test_stdio(self):
        requests=[dict(jsonrpc='2.0',id=1,method='initialize',params={'protocolVersion':'2025-06-18'}),
                  dict(jsonrpc='2.0',method='notifications/initialized'),
                  dict(jsonrpc='2.0',id=2,method='tools/list'),
                  dict(jsonrpc='2.0',id=3,method='tools/call',params=dict(name='corpus_status')),
                  dict(jsonrpc='2.0',id=4,method='tools/call',params=dict(name='search_evidence',arguments=dict(snapshot=self.idx.snapshot,query='alpha'))),
                  dict(jsonrpc='2.0',id=5,method='tools/call',params=dict(name='read_evidence',arguments=dict(snapshot='wrong',id='x')))]
        p=subprocess.run([sys.executable,str(Path(__file__).with_name('pockettl0n.py')),'serve',str(self.path)],input='\n'.join(map(wire,requests))+'\n',text=True,capture_output=True,check=True,timeout=10)
        r=list(map(json.loads,p.stdout.splitlines()))
        self.assertEqual([x['id'] for x in r],[1,2,3,4,5]); self.assertEqual(r[0]['result']['protocolVersion'],'2025-06-18')
        self.assertEqual(len(r[1]['result']['tools']),3)
        self.assertEqual(r[2]['result']['structuredContent'],self.stats)
        self.assertEqual(len(r[3]['result']['structuredContent']['evidence']),2)
        self.assertTrue(r[4]['result']['isError'])


if __name__=='__main__': unittest.main()
