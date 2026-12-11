"""Offline world roster and strict certificate harvest; Dory is a localhost teacher only."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

N = 11
MAX_DEPTH = 8
NS = 'DORY-LDT-DISTILL-01-v1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def key(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def roster(train=12, dev=8, queries=4, salt='development-v1'):
    if not (1 <= train and 1 <= dev and train+dev <= 110 and 1 <= queries <= N):
        raise ValueError('invalid roster size')
    rng = random.Random(key([NS, salt])); rows=[]; seen=set()
    for family in ('pointer', 'affine'):
        for split,count in (('train',train),('dev',dev)):
            for _ in range(count):
                for attempt in range(10000):
                    if family=='pointer': table=[rng.randrange(N) for _ in range(N)]; spec={'table':table}
                    else:
                        a,b=rng.randrange(1,N),rng.randrange(N); table=[(a*i+b)%N for i in range(N)]; spec={'a':a,'b':b}
                    world=key(table)
                    if world not in seen: break
                else: raise ValueError('world universe exhausted')
                seen.add(world)
                for start in rng.sample(range(N),queries):
                    depth=rng.randint(1,6) if split=='train' else rng.randint(1,8)
                    row=dict(schema=NS,world=world,split=split,family=family,table=table,spec=spec,start=start,depth=depth)
                    rows.append(dict(row,id=key(row)))
    audit_roster(rows)
    return rows


def audit_roster(rows):
    groups={}; ids=set()
    if not rows: raise ValueError('empty roster')
    for r in rows:
        if r['schema']!=NS or r['split'] not in ('train','dev') or r['family'] not in ('pointer','affine'):
            raise ValueError('invalid row')
        table=r['table']
        if len(table)!=N or any(type(x)!=int or not 0<=x<N for x in table): raise ValueError('bad table')
        if r['world']!=key(table) or r['id']!=key({k:v for k,v in r.items() if k!='id'}): raise ValueError('hash mismatch')
        if r['id'] in ids or groups.setdefault(r['world'],r['split'])!=r['split']: raise ValueError('duplicate query or world leakage')
        if not 0<=r['start']<N or not 1<=r['depth']<=MAX_DEPTH: raise ValueError('bad start/depth')
        if r['family']=='affine' and table!=[(r['spec']['a']*i+r['spec']['b'])%N for i in range(N)]: raise ValueError('affine mismatch')
        ids.add(r['id'])


def solve(row):
    s=row['start']; states=[]
    for _ in range(row['depth']):
        s=row['table'][s]; states.append(s)
    return {'states':states,'answer':s}


def verify(row, text):
    def no_duplicates(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError('duplicate key')
            d[k]=v
        return d
    try: obj=json.loads(text,object_pairs_hook=no_duplicates)
    except (ValueError,TypeError,RecursionError): return {'valid':False,'answer_correct':False,'reason':'json'}
    if not isinstance(obj,dict) or set(obj)!= {'states','answer'}: return {'valid':False,'answer_correct':False,'reason':'schema'}
    expected=solve(row); answer=type(obj['answer']) is int and obj['answer']==expected['answer']
    states=obj['states']
    if not isinstance(states,list) or len(states)!=row['depth'] or any(type(x)!=int or not 0<=x<N for x in states):
        return {'valid':False,'answer_correct':answer,'reason':'states_shape'}
    previous=row['start']
    for s in states:
        if row['table'][previous]!=s: return {'valid':False,'answer_correct':answer,'reason':'transition'}
        previous=s
    return {'valid':bool(answer),'answer_correct':answer,'reason':'ok' if answer else 'answer'}


def prompt(row):
    rule=('table indexed from 0: '+str(row['table'])) if row['family']=='pointer' else f"s <- ({row['spec']['a']}*s+{row['spec']['b']}) mod {N}"
    return f"Rule: {rule}. Start s={row['start']}. Apply rule exactly {row['depth']} times. Return only JSON with keys states (integer list after each step, excluding start) and answer (final integer)."


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): raise ValueError('redirect forbidden')


def endpoint(url):
    p=urlsplit(url)
    if p.scheme!='http' or p.hostname not in ('127.0.0.1','localhost','::1') or p.username or p.password or p.query or p.fragment or p.path not in ('','/'):
        raise ValueError('localhost HTTP root only')
    return url.rstrip('/')+'/v1/chat/completions'


def request(url, messages, max_tokens, timeout):
    data=dict(model='dory',messages=messages,temperature=0,seed=17,max_tokens=max_tokens,stream=False)
    req=Request(endpoint(url),data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    opener=build_opener(ProxyHandler({}),NoRedirect())
    with opener.open(req,timeout=timeout) as f: raw=f.read(2*1024*1024+1)
    if len(raw)>2*1024*1024: raise ValueError('response cap')
    r=json.loads(raw); c=r['choices'][0]
    return c['message'].get('content') or '',c.get('finish_reason'),r.get('usage',{}),r.get('timings',{})


def harvest(rows,path,fixture=False,url=None,max_tokens=256,timeout=90,max_seconds=1800,identity=None):
    audit_roster(rows); start=time.monotonic()
    if not fixture and not identity: raise ValueError('runtime identity required')
    with Path(path).open('x',encoding='utf-8') as out:
        for i,r in enumerate(x for x in rows if x['split']=='train'):
            messages=[{'role':'user','content':prompt(r)}]
            for attempt in range(2):
                if time.monotonic()-start>=max_seconds: return
                t=time.monotonic()
                try:
                    if fixture:
                        o=solve(r)
                        if i%7==0 or (i%3==0 and attempt==0): o['states'][0]=(o['states'][0]+1)%N
                        raw,finish,usage,timings=json.dumps(o),'stop',{},{}
                    else: raw,finish,usage,timings=request(url,messages,max_tokens,min(timeout,max(1,max_seconds-(time.monotonic()-start))))
                    v=verify(r,raw)
                    if finish=='length': v=dict(v,valid=False,reason='truncated')
                    rec=dict(id=r['id'],world=r['world'],split='train',attempt=attempt,fixture=fixture,raw=raw,finish=finish,usage=usage,timings=timings,seconds=time.monotonic()-t,verification=v)
                except Exception as e:
                    rec=dict(id=r['id'],world=r['world'],split='train',attempt=attempt,fixture=fixture,error=type(e).__name__,seconds=time.monotonic()-t)
                    out.write(json.dumps(rec)+'\n'); out.flush(); raise
                out.write(json.dumps(rec,allow_nan=False)+'\n'); out.flush()
                if v['valid']: break
                messages=[{'role':'user','content':prompt(r)+' Previous proposal failed '+v['reason']+'. Recompute the certificate.'}]


def accepted(rows,path):
    audit_roster(rows); train={r['id']:r for r in rows if r['split']=='train'}; good={}; repaired=set(); tries=set(); fixture=None
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        r=json.loads(line); rid=r['id']; attempt=r['attempt']
        if rid not in train or r['split']!='train' or r['world']!=train[rid]['world'] or attempt not in (0,1) or (rid,attempt) in tries or rid in good or (attempt==1 and (rid,0) not in tries): raise ValueError('invalid harvest custody')
        tries.add((rid,attempt))
        if fixture is None: fixture=r['fixture']
        if r['fixture']!=fixture: raise ValueError('mixed evidence tiers')
        if 'error' in r: continue
        v=verify(train[rid],r['raw'])
        if r['finish']=='length': v=dict(v,valid=False,reason='truncated')
        if v!=r['verification']: raise ValueError('verification mismatch')
        if v['valid']:
            good[rid]=json.loads(r['raw'])
            if attempt==1: repaired.add(rid)
    return good,repaired,bool(fixture)


def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('make'); a.add_argument('--out',required=True,type=Path); a.add_argument('--train',type=int,default=12); a.add_argument('--dev',type=int,default=8); a.add_argument('--queries',type=int,default=4)
    a=sub.add_parser('harvest'); a.add_argument('--roster',required=True,type=Path); a.add_argument('--out',required=True,type=Path); a.add_argument('--fixture',action='store_true'); a.add_argument('--url',default='http://127.0.0.1:8080'); a.add_argument('--gguf',type=Path); a.add_argument('--sha256'); a.add_argument('--server-log',type=Path); a.add_argument('--runtime-revision'); a.add_argument('--loops',type=int,choices=(1,2,4)); a.add_argument('--cache',choices=('per_loop','last_loop')); a.add_argument('--max-seconds',type=int,default=1800); a.add_argument('--max-tokens',type=int,default=256)
    a=p.parse_args()
    if a.cmd=='make':
        with a.out.open('x',encoding='utf-8') as f: json.dump(roster(a.train,a.dev,a.queries),f,indent=2)
    else:
        if a.out.exists(): raise FileExistsError(a.out)
        rows=json.loads(a.roster.read_text(encoding='utf-8')); identity=None
        if not a.fixture:
            if not all((a.gguf,a.sha256,a.server_log,a.runtime_revision,a.loops,a.cache)): p.error('live run requires explicit local runtime identity and model hash')
            if sha(a.gguf)!=a.sha256 or a.server_log.stat().st_size==0: raise ValueError('runtime inventory mismatch')
            endpoint(a.url)
            identity=dict(model_sha256=a.sha256,model_bytes=a.gguf.stat().st_size,server_log_sha256=sha(a.server_log),runtime_revision=a.runtime_revision,operator_reported_loops=a.loops,cache=a.cache,latent_access=False)
        dump(a.out.with_suffix('.manifest.json'),dict(roster_sha256=sha(a.roster),fixture=a.fixture,identity=identity,max_seconds=a.max_seconds,max_tokens=a.max_tokens))
        harvest(rows,a.out,fixture=a.fixture,url=a.url,max_tokens=a.max_tokens,max_seconds=a.max_seconds,identity=identity)
        good,repair,fixture=accepted(rows,a.out); print(json.dumps(dict(accepted=len(good),repaired=len(repair),fixture=fixture)))


if __name__=='__main__': main()
