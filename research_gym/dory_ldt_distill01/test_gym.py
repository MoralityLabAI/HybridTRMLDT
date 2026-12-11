import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import gym
import student


class GymTest(unittest.TestCase):
    def test_roster(self):
        rows=gym.roster(4,3,2); self.assertEqual(rows,gym.roster(4,3,2)); self.assertEqual(len(rows),28)
        self.assertFalse({r['world'] for r in rows if r['split']=='train'} & {r['world'] for r in rows if r['split']=='dev'})
    def test_verify(self):
        r=gym.roster(2,2,1)[0]; c=gym.solve(r); self.assertTrue(gym.verify(r,json.dumps(c))['valid']); c['states'][0]=(c['states'][0]+1)%gym.N; self.assertFalse(gym.verify(r,json.dumps(c))['valid'])
        self.assertFalse(gym.verify(r,'{"states":[],"answer":0,"answer":1}')['valid']); self.assertFalse(gym.verify(r,'{}')['valid'])
    def test_endpoint(self):
        self.assertEqual(gym.endpoint('http://127.0.0.1:8080'),'http://127.0.0.1:8080/v1/chat/completions')
        for url in ('https://example.com','http://127.0.0.1@evil.example','http://localhost/other','http://localhost?x=1'):
            with self.assertRaises(ValueError): gym.endpoint(url)
    def test_harvest(self):
        with TemporaryDirectory() as tmp:
            rows=gym.roster(4,3,2); p=Path(tmp)/'fixture.jsonl'; gym.harvest(rows,p,fixture=True); g,r,f=gym.accepted(rows,p); self.assertTrue(f); self.assertEqual(len(g),13); self.assertEqual(len(r),5)
            for rec in g: self.assertEqual(g[rec],gym.solve(next(x for x in rows if x['id']==rec)))
            records=p.read_text().splitlines(); p.write_text('\n'.join(records+[records[0]])+'\n')
            with self.assertRaises(ValueError): gym.accepted(rows,p)
    def test_certify(self):
        r=gym.roster(2,2,1)[0]; c=gym.solve(r); self.assertTrue(student.certify(r,c['states'],c['answer'])['certificate']); c['states'][0]=(c['states'][0]+1)%gym.N; self.assertFalse(student.certify(r,c['states'],c['answer'])['certificate'])


if __name__=='__main__': unittest.main()
