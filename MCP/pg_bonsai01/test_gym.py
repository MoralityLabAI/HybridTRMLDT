import sys
import unittest
from pathlib import Path

try:
    from gym import *
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gym import *
class TestGym(unittest.TestCase):
    def test_oracle(self):
        for i in range(64):
            w=world('test',i);e=Env(w,True)
            for r in w['records']:
                if r['ref'] in w['gold']:self.assertIsNone(cert(w,r))
            while not e.done:
                o=e.options();e.step(o[e.teacher(o)])
            self.assertTrue(e.ok,w['root'])
    def test_unknown(self):
        w=world('test',5);r=dict(entity=w['entity'],slot=0,epoch=None,trust=None);self.assertIsNone(cert(w,r));self.assertFalse(valid(w,r))
    def test_early_stop(self):
        for i in (-1,-2):
            e=Env(world('test',3));e.step(e.options()[i]);self.assertFalse(e.ok)
    def test_splits(self):
        a=world('train',0);b=world('test',0);self.assertNotEqual(a['entity'],b['entity']);self.assertFalse(set(a['gold'])&set(b['gold']))
    def test_stale(self):
        e=Env(world('test',2));e.step(e.options()[0]);e.step(next(o for o in e.options() if o[0]=='reuse'));self.assertEqual(e.rejects,1);self.assertFalse(e.read)
    def test_shapes(self):
        if torch is None:self.skipTest('torch not installed')
        m=Router();e=Env(world('dev',0));l,d,h=m(feats(e.options()));self.assertEqual(len(l),len(e.options()));self.assertEqual(h.shape,(1,48))
if __name__=='__main__':unittest.main()
