import copy
import unittest
import numpy as np
if __package__:
    from .curriculum import build_schedule, validate_schedule, retract, sigmoid, digest
else:
    from curriculum import build_schedule, validate_schedule, retract, sigmoid, digest

class TestCurriculum(unittest.TestCase):
    def setUp(self):
        self.worlds=[{"root":str(i),"split":"adapter_train","period":1+i%2} for i in range(8)]
        self.cfg={"adapter_steps":4,"batch":4}

    def test_budget_and_replay(self):
        arms=[build_schedule(self.worlds,self.cfg,137,mode=m,weights=w)
              for m,w in [("uniform",None),("rco_primitive",None),
                          ("rco_weighted",{"period:1":"1/4","period:2":"1/8"})]]
        self.assertEqual({a["supervised_tokens"] for a in arms},{64})
        self.assertEqual({a["replay_tokens"] for a in arms},{0})
        self.assertEqual(len({tuple(r["cut"] for r in a["rows"]) for a in arms}),1)
        for a in arms:
            self.assertTrue(validate_schedule(a,self.worlds,self.cfg))

    def test_deterministic(self):
        args=(self.worlds,self.cfg,137)
        self.assertEqual(build_schedule(*args,mode="rco_primitive"),
                         build_schedule(*args,mode="rco_primitive"))

    def test_split(self):
        wrong=copy.deepcopy(self.worlds)
        wrong[-1]["split"]="dev"
        with self.assertRaises(ValueError):
            build_schedule(wrong,self.cfg,137)

    def test_tamper(self):
        r=build_schedule(self.worlds,self.cfg,137)
        r["rows"][0]["ids"][0]=9
        with self.assertRaises(ValueError):
            validate_schedule(r,self.worlds,self.cfg)

    def test_rehashed_false_metric(self):
        r=build_schedule(self.worlds,self.cfg,137)
        r["root_cut_coverage"] += 1
        r["schedule_hash"]=digest({k:v for k,v in r.items() if k!="schedule_hash"})
        with self.assertRaises(ValueError):
            validate_schedule(r,self.worlds,self.cfg)

    def test_invalid_masses(self):
        with self.assertRaises(ValueError):
            build_schedule(self.worlds,self.cfg,137,mode="rco_weighted")
        with self.assertRaises(ValueError):
            build_schedule(self.worlds,self.cfg,137,mode="rco_weighted",weights={"period:1":"2","period:2":"1"})

    def test_retraction(self):
        a=retract(np.arange(8,dtype=float),3)
        self.assertAlmostEqual(float(sigmoid(a).sum()),3,places=8)
if __name__=="__main__":
    unittest.main()
