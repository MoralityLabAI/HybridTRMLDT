"""Reconstruct fixture actions and compare outcomes, packets and accounting."""
import argparse,json
from pathlib import Path
from gym import Env,world

def replay(path):
    count=0
    for line in path.read_text().splitlines():
        r=json.loads(line);split,i=r['root'].split(':');e=Env(world(split,int(i)),r['arm'] in ('oracle','lexical_gate','trm_gate','trm_reset_gate'))
        for t in r['tape']:
            a=t['action'];o=next(o for o in e.options() if o[0]==a['kind'] and o[1]==a['index'] and (o[2]['ref'] if o[2] else None)==a['ref']);e.step(o);assert e.tape[-1]==t,(r['root'],r['arm'])
        assert (e.ok,e.steps,e.cost,e.packet,e.repeats,e.rejects,e.excluded)==(r['success'],r['steps'],r['proxy'],r['packet'],r['repeats'],r['stale_rejections'],r['exact_excluded']);count+=1
    return count
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);a=p.parse_args();print('Replayed episodes:',sum(replay(p) for p in a.paths))
