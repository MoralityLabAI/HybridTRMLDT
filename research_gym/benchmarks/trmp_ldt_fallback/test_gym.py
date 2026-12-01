import itertools,unittest,numpy as np
from gym import Episode,NativeBackend,verify_sat
class TestGym(unittest.TestCase):
    def setUp(self):
        self.unsat=np.array(list(itertools.product((-1,1),repeat=3)),np.int32)*np.arange(1,4,dtype=np.int32);self.sat=self.unsat[:-1].copy();self.e=NativeBackend('qffd_reset')
    def tearDown(self):self.e.close()
    def test_sat_unsat_reset(self):
        for clauses,status in [(self.unsat,'UNSAT'),(self.sat,'SAT'),(self.unsat,'UNSAT')]:
            with Episode(3,clauses,1,self.e) as ep:
                ep.step({'action':'fallback'});self.assertEqual(ep.status,status)
                if status=='SAT':self.assertTrue(verify_sat(clauses,ep.assignment,3))
                else:self.assertFalse(ep.receipt()['proof_export_eligible'])
    def test_budget_and_terminal(self):
        with Episode(3,self.unsat,1,self.e,max_flips=7,max_candidates=1) as ep:
            ep.step({'action':'start','noise':.35})
            with self.assertRaises(ValueError):ep.step({'action':'start','noise':.35})
            with self.assertRaises(ValueError):ep.step({'action':'advance','candidate':0,'flips':8})
            ep.step({'action':'advance','candidate':0,'flips':7});self.assertEqual(ep.used,7)
            ep.step({'action':'abstain'});self.assertEqual(ep.status,'UNKNOWN')
            with self.assertRaises(RuntimeError):ep.step({'action':'fallback'})
    def test_phase_no_constraints(self):
        for phase in ('none','best','shuffled'):
            with Episode(3,self.unsat,2,self.e) as ep:
                ep.step({'action':'start','noise':.35});ep.step({'action':'advance','candidate':0,'flips':16});ep.step({'action':'fallback','phase':phase});self.assertEqual(ep.status,'UNSAT')
    def test_invalid_formula(self):
        with self.assertRaises(ValueError):Episode(3,[[1,1,2]],0,self.e)
    def test_soft_budget(self):
        with Episode(3,self.unsat,1,self.e,soft_cpu_ns=1) as ep:
            with self.assertRaises(RuntimeError):ep.step({'action':'start','noise':.35})
            ep.step({'action':'abstain'});self.assertEqual(ep.status,'UNKNOWN')
    def test_no_truth_in_observation(self):
        with Episode(3,self.sat,5,self.e) as ep:
            o=ep.observe(True);self.assertIn('clauses',o);self.assertNotIn('truth',o);self.assertNotIn('assignment',o)
if __name__=='__main__':unittest.main()
