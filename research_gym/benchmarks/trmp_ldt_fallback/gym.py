"""TRMP-LDT-FALLBACK-GYM-01: CPU-only certificate-aware solver control.
Gym actions expose only public constraints and current search diagnostics.
UNSAT from a solver is a trusted verdict, not an independently checked proof.
"""
from __future__ import annotations
import argparse, ctypes as ct, json, random, time
from pathlib import Path
import numpy as np
import native_api as f
f.lib.native_solve_hint.argtypes=[f.P,f.I,f.I,f.P,f.P,f.I,f.P]
f.lib.native_solve_hint.restype=f.I
BACKENDS={'default_reset':1,'sat_reset':0,'simple_reset':2,'qffd_reset':3}
NOISES=(.15,.35,.55)

def verify_sat(clauses,assignment,n):
    return len(assignment)==n and all(x in (0,1) for x in assignment) and all(any(bool(assignment[abs(int(l))-1])==(l>0) for l in row) for row in clauses)

class NativeBackend:
    def __init__(self,mode='default_reset'):
        t=f.clock();self.mode=mode;self.ptr=f.lib.native_new(BACKENDS[mode]);self.setup_cpu_ns=f.clock()-t
    def solve(self,n,c,hint=None):
        a=np.empty(n,np.int8);res=f.lib.native_solve_hint(self.ptr,n,len(c),c.ctypes.data,a.ctypes.data,1,None if hint is None else hint.ctypes.data)
        if res==1:
            if not verify_sat(c,a.tolist(),n):raise RuntimeError('invalid native SAT witness')
            return 'SAT',a.tolist(),'independent_sat_certificate'
        if res==-1:return 'UNSAT',None,'trusted_solver_verdict'
        return 'UNKNOWN',None,'solver_unknown'
    def close(self):
        if self.ptr:f.lib.native_free(self.ptr);self.ptr=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

class Candidate:
    def __init__(self,n,c,seed,noise):
        self.ptr=f.lib.search_new(n,len(c),c.ctypes.data,seed,noise);self.stats=np.zeros(5,np.int32);self.n=n;self.noise=noise;self.advance(0)
    def advance(self,k):f.lib.search_advance(self.ptr,k,self.stats.ctypes.data)
    def best(self):
        a=np.empty(self.n,np.int8);f.lib.search_answer(self.ptr,a.ctypes.data);return a
    def close(self):
        if self.ptr:f.lib.search_free(self.ptr);self.ptr=None

class Episode:
    def __init__(self,n,clauses,seed,backend,*,max_flips=8192,max_candidates=4,soft_cpu_ns=None):
        t=f.clock();self.n=int(n);self.c=np.ascontiguousarray(clauses,dtype=np.int32);self.seed=int(seed);self.backend=backend
        if self.n<3 or self.c.ndim!=2 or self.c.shape[1]!=3 or len(self.c)==0:raise ValueError('nonempty 3-CNF required')
        if (np.abs(self.c)<1).any() or (np.abs(self.c)>self.n).any() or any(len(set(map(abs,row)))!=3 for row in self.c.tolist()):raise ValueError('three distinct valid variables per clause required')
        if max_flips<0 or max_candidates<1 or (soft_cpu_ns is not None and soft_cpu_ns<=0):raise ValueError('invalid budget')
        self.max_flips=max_flips;self.max_candidates=max_candidates;self.soft_cpu_ns=soft_cpu_ns;self.candidates=[];self.used=0;self.done=False;self.status='UNKNOWN';self.evidence='none';self.assignment=None;self.actions=[];self.cpu_ns=f.clock()-t
    def observe(self,include_formula=False):
        q=dict(n=self.n,m=len(self.c),density=len(self.c)/self.n,remaining_flips=self.max_flips-self.used,remaining_candidates=self.max_candidates-len(self.candidates),used_flips=self.used,cpu_ns=self.cpu_ns,soft_cpu_ns=self.soft_cpu_ns,done=self.done,status=self.status,candidates=[dict(id=i,noise=c.noise,used=int(c.stats[0]),best_unsatisfied=int(c.stats[1]),current_unsatisfied=int(c.stats[2]),last_improvement=int(c.stats[3]),stall=int(c.stats[4])) for i,c in enumerate(self.candidates)])
        if include_formula:q['clauses']=self.c.tolist()
        return q
    def _finish(self,status,assignment,evidence):self.done=True;self.status=status;self.assignment=assignment;self.evidence=evidence
    def _maybe_sat(self,c):
        if int(c.stats[1])==0:
            a=c.best().tolist()
            if not verify_sat(self.c,a,self.n):raise RuntimeError('local search claimed invalid certificate')
            self._finish('SAT',a,'independent_sat_certificate')
    def step(self,action):
        if self.done:raise RuntimeError('terminal episode')
        t=f.clock();kind=action.get('action');a=dict(action)
        if self.soft_cpu_ns is not None and self.cpu_ns>=self.soft_cpu_ns and kind!='abstain':raise RuntimeError('soft budget reached; abstain required')
        if kind=='start':
            noise=float(a['noise'])
            if noise not in NOISES or len(self.candidates)>=self.max_candidates:raise ValueError('invalid candidate start')
            i=len(self.candidates);c=Candidate(self.n,self.c,self.seed+104729*i,noise);self.candidates.append(c);self._maybe_sat(c)
        elif kind=='advance':
            i=a['candidate'];k=a['flips']
            if type(i) is not int or not 0<=i<len(self.candidates) or type(k) is not int or not 0<k<=self.max_flips-self.used:raise ValueError('invalid advance/budget')
            c=self.candidates[i];old=int(c.stats[0]);c.advance(k);self.used+=int(c.stats[0])-old;self._maybe_sat(c)
        elif kind=='fallback':
            hint=None;phase=a.get('phase','none')
            if phase not in ('none','best','shuffled'):raise ValueError('invalid phase')
            if phase!='none':
                if not self.candidates:raise ValueError('phase needs candidate')
                c=min(self.candidates,key=lambda x:int(x.stats[1]));hint=c.best()
                if phase=='shuffled':np.random.default_rng(self.seed+99991).shuffle(hint)
            self._finish(*self.backend.solve(self.n,self.c,hint))
        elif kind=='abstain':self._finish('UNKNOWN',None,'abstained')
        else:raise ValueError('unknown action')
        elapsed=f.clock()-t;self.cpu_ns+=elapsed;self.actions.append(dict(action=a,cpu_ns=elapsed,observation=self.observe()))
        return self.observe()
    def receipt(self,cost_per_ms=.01):
        # Trusted solver UNSAT may be used for a routing reward; proof-only export is stricter.
        completed=int(self.status in ('SAT','UNSAT'));verified_sat=int(self.evidence=='independent_sat_certificate')
        return dict(schema='TRMP-LDT-FALLBACK-GYM-01/v1',seed=self.seed,n=self.n,clauses=self.c.tolist(),status=self.status,evidence=self.evidence,assignment=self.assignment,completed=completed,verified_sat=verified_sat,proof_export_eligible=bool(verified_sat),cpu_ns=self.cpu_ns,used_flips=self.used,actions=self.actions,reward=completed-cost_per_ms*self.cpu_ns/1e6,cost_per_ms=cost_per_ms,backend=self.backend.mode,backend_setup_cpu_ns=self.backend.setup_cpu_ns)
    def close(self):
        t=f.clock()
        for c in self.candidates:c.close()
        self.cpu_ns+=f.clock()-t
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def static_policy(ep,cap,noise,phase='none'):
    if cap:
        ep.step({'action':'start','noise':noise})
        if not ep.done:ep.step({'action':'advance','candidate':0,'flips':cap})
    if not ep.done:ep.step({'action':'fallback','phase':phase if cap else 'none'})

def evaluate(config,roots,count,seed_base):
    strata=config['strata'];results=[];pools={m:NativeBackend(m) for m in set(config['selected'].values())}
    try:
        for root in range(roots):
            for j,(n,d) in enumerate(strata):
                for k in range(count):
                    seed=seed_base+root*10000+j*100+k;c=f.formula(seed,n,d);cap,noise=config['choices']['plain'][str(j)];back=pools[config['selected'][str(j)]];status=None
                    modes=['direct','static','hint','shuffled_hint'];random.Random(seed).shuffle(modes)
                    for mode in modes:
                        ep=Episode(n,c,seed+50000,back)
                        try:static_policy(ep,0 if mode=='direct' else cap,noise,{'hint':'best','shuffled_hint':'shuffled'}.get(mode,'none'))
                        finally:ep.close()
                        r=ep.receipt();assert status is None or r['status']==status;status=r['status'];results.append(dict(root=root,stratum=j,mode=mode,**r))
    finally:
        for back in pools.values():back.close()
    return results

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='frozen_policy.json');p.add_argument('--roots',type=int,default=1);p.add_argument('--count',type=int,default=1);p.add_argument('--seed',type=int,default=5110000);p.add_argument('--out',default='gym_receipts.jsonl');a=p.parse_args()
    if a.roots<1 or a.count<1 or a.seed<5000000:raise ValueError('use new roots; reserved historical confirmation not accessible')
    config=json.load(open(a.config));r=evaluate(config,a.roots,a.count,a.seed)
    Path(a.out).write_text(''.join(json.dumps(q,separators=(',',':'))+'\n' for q in r));print(json.dumps({m:dict(n=len(v),mean_cpu_ms=float(np.mean([q['cpu_ns']/1e6 for q in v])),completed=sum(q['completed'] for q in v),verified_sat=sum(q['verified_sat'] for q in v)) for m in sorted({q['mode'] for q in r}) for v in [[q for q in r if q['mode']==m]]},indent=2))
if __name__=='__main__':main()
