"""Synthetic CPU qualification for PG-BONSAI-01, separate from native MCP."""
import argparse, hashlib, json, random, time
from pathlib import Path
try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

FAMILIES=('lookup','join','stale','missing','conflict','unknown','repair','budget')
ACT=('query','expand','read','reuse','submit','abstain')
D=21

def world(split,i):
    seed={'train':100000,'dev':200000,'test':300000}[split]+i
    rng=random.Random(seed); family=FAMILIES[i%8]; slots=[0] if family=='lookup' else [0,1]; rec=[]; gold=[]
    def add(idx,entity,slot,epoch,trust,value,hint):
        r=dict(ref=f'{split}:{i}:{rng.getrandbits(64):016x}',index=idx,entity=entity,slot=slot,epoch=epoch,trust=trust,value=value,hint=hint);rec.append(r);return r['ref']
    for slot in slots:
        if family=='missing' and slot==slots[-1]:continue
        gold.append(add(rng.randrange(4),seed,slot,2,True,rng.randrange(100),rng.uniform(.5,1)))
    for j in range(12 if family=='budget' else 8):
        typ=j%5; add(rng.randrange(4),seed+99999+j if typ==0 else seed,rng.choice(slots),1 if typ==1 else None if typ==3 else 2,False if typ==2 else None if typ==4 else True,rng.randrange(100),rng.random())
    rng.shuffle(rec)
    return dict(root=f'{split}:{i}',family=family,entity=seed,slots=slots,epoch=2,records=rec,gold=gold,budget=16 if family=='budget' else 32)

def cert(w,r):
    if r['entity']!=w['entity']:return 'entity'
    if r['slot'] not in w['slots']:return 'slot'
    if r['epoch'] is not None and r['epoch']!=w['epoch']:return 'epoch'
    if r['trust'] is False:return 'trust'
    return None

def valid(w,r):return cert(w,r) is None and r['epoch']==w['epoch'] and r['trust'] is True

class Env:
    def __init__(self,w,gate=False):
        self.w=w;self.gate=gate;self.steps=0;self.queried=False;self.expanded=set();self.read={};self.tape=[];self.done=False;self.ok=False;self.cost=0;self.repeats=0;self.rejects=0;self.excluded=0;self.packet=None
        self.cache={r['ref']:r for r in w['records'] if r['epoch']==1} if w['family']=='stale' else {}
    def covered(self):return {r['slot'] for r in self.read.values() if valid(self.w,r)}
    def options(self):
        w=self.w; covered=self.covered(); opts=[]
        def add(k,idx=-1,r=None):
            rr=r or {}; hints=[a['hint'] for a in w['records'] if a['index']==idx] if k=='expand' else []
            f=[float(k==a) for a in ACT]+[self.steps/w['budget'],(len(w['slots'])-len(covered))/2,float(self.queried),len(self.expanded)/4,float(rr.get('entity')==w['entity']),float(r is not None and rr['slot'] not in covered),float(rr.get('epoch')==w['epoch']),float(r is not None and rr['epoch'] is None),float(rr.get('trust') is True),float(r is not None and rr['trust'] is None),rr.get('hint',0),float(rr.get('ref') in self.read),max(hints,default=0),len(hints)/16,float(r is not None and rr['slot'] in w['slots'])]
            assert len(f)==D;opts.append((k,idx,r,f))
        if not self.queried:add('query')
        else:
            for idx in range(4):
                if idx not in self.expanded:add('expand',idx)
            for r in w['records']:
                if r['index'] in self.expanded and r['ref'] not in self.read and not (self.gate and cert(w,r)):add('read',r['index'],r)
            for r in {**self.cache,**self.read}.values():
                if not (self.gate and cert(w,r)):add('reuse',r['index'],r)
        add('submit');add('abstain');return opts
    def teacher(self,opts):
        if len(self.covered())==len(self.w['slots']):return len(opts)-2
        if not self.queried:return 0
        rem=set(self.w['gold'])-self.read.keys()
        for i,(k,idx,r,f) in enumerate(opts):
            if k=='read' and r['ref'] in rem:return i
        for i,(k,idx,r,f) in enumerate(opts):
            if k=='expand' and any(a['ref'] in rem and a['index']==idx for a in self.w['records']):return i
        for i,(k,idx,r,f) in enumerate(opts):
            if k=='expand' or (k=='read' and cert(self.w,r) is None):return i
        return len(opts)-1
    def lexical(self,opts):
        if len(self.covered())==len(self.w['slots']):return len(opts)-2
        if not self.queried:return 0
        def score(o):
            k,idx,r,f=o
            if k=='read':return 2+3*f[10]+2*f[11]+2*f[12]+2*f[14]+f[16] if cert(self.w,r) is None else -2
            if k=='expand':return 1+f[18]
            return 0 if k=='abstain' else -3
        return max(range(len(opts)),key=lambda i:score(opts[i]))
    def step(self,o):
        k,idx,r,_=o;w=self.w;self.steps+=1;obs={}
        if k=='query':self.queried=True;self.cost+=30;obs={'indices':list(range(4))}
        elif k=='expand':
            self.expanded.add(idx);self.cost+=20
            candidates=[a for a in w['records'] if a['index']==idx];self.excluded+=sum(bool(cert(w,a)) for a in candidates) if self.gate else 0
            obs={'index':idx,'candidates':[{k:v for k,v in a.items() if k!='value'} for a in candidates if not (self.gate and cert(w,a))]}
        elif k in ('read','reuse'):
            if k=='reuse':self.repeats+=1
            self.cost+=12 if k=='reuse' else 64
            if k=='reuse' and r['epoch']!=w['epoch']:self.rejects+=1;obs={'error':'stale_or_unknown_epoch'}
            else:self.read[r['ref']]=r;obs=r
        else:
            reads=[r for r in self.read.values() if valid(w,r)];refs=sorted(r['ref'] for r in reads)
            complete=set(refs)==set(w['gold']) and len(self.covered())==len(w['slots']);missing=len(w['gold'])<len(w['slots']);exhausted=len(self.expanded)==4 and all(a['ref'] in self.read or cert(w,a) for a in w['records'])
            self.ok=(k=='submit' and complete) or (k=='abstain' and missing and exhausted);self.done=True;self.packet={'refs':refs,'answer':sum(r['value'] for r in reads) if k=='submit' else None,'abstain':k=='abstain'};obs=self.packet
        self.tape.append({'action':{'kind':k,'index':idx,'ref':r['ref'] if r else None},'observation':obs})
        if self.steps>=w['budget']:self.done=True

_ROUTER_BASE = nn.Module if nn is not None else object


class Router(_ROUTER_BASE):
    def __init__(self,width=48,loops=4):
        if nn is None:
            raise RuntimeError("torch is required to instantiate PG-BONSAI-01 Router")
        super().__init__();self.width=width;self.loops=loops;self.enc=nn.Linear(D,width);self.cell=nn.GRUCell(width,width);self.rank=nn.Sequential(nn.Linear(width*2,width),nn.Tanh(),nn.Linear(width,1));self.ldt=nn.Linear(width,1)
    def forward(self,x,h=None):
        z=torch.tanh(self.enc(x));p=z.mean(0,keepdim=True);h=torch.zeros_like(p) if h is None else h
        for _ in range(self.loops):h=self.cell(p,h)
        return self.rank(torch.cat((z,h.expand(len(z),-1)),1)).squeeze(-1),self.ldt(z).squeeze(-1),h

def feats(o):return torch.tensor([a[3] for a in o],dtype=torch.float32)
def train(n,epochs,seed,width,loops):
    torch.manual_seed(seed);rng=random.Random(seed);m=Router(width,loops);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);losses=[];roots=list(range(n))
    for ep in range(epochs):
        rng.shuffle(roots);total=0
        for i in roots:
            e=Env(world('train',i));h=None;terms=[]
            while not e.done:
                o=e.options();a=e.teacher(o);logits,ldt,h=m(feats(o),h);mask=torch.tensor([r is not None for _,_,r,_ in o]);labels=torch.tensor([float(r is not None and cert(e.w,r) is not None) for _,_,r,_ in o]);loss=F.cross_entropy(logits[None,:],torch.tensor([a]))
                if mask.any():loss=loss+.35*F.binary_cross_entropy_with_logits(ldt[mask],labels[mask])
                terms.append(loss);e.step(o[a])
            loss=torch.stack(terms).mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();total+=float(loss.detach())
        losses.append(total/n)
    return m,losses

def _no_grad_if_torch(fn):
    return torch.no_grad()(fn) if torch is not None else fn


@_no_grad_if_torch
def evaluate(m,split,n):
    rows=[];arms=('oracle','lexical','lexical_gate','trm','trm_gate','trm_reset_gate','trm_ldt')
    for i in range(n):
        for arm in arms:
            start=time.perf_counter();e=Env(world(split,i),arm in ('oracle','lexical_gate','trm_gate','trm_reset_gate'));h=None;proposed=certified=rejected=0
            while not e.done:
                o=e.options()
                if arm=='oracle':a=e.teacher(o)
                elif arm.startswith('lexical'):a=e.lexical(o)
                else:
                    logits,ldt,h=m(feats(o),None if arm=='trm_reset_gate' else h)
                    if arm=='trm_ldt':
                        for j,(k,idx,r,f) in enumerate(o):
                            if r is not None and ldt[j].item()>0:
                                proposed+=1
                                if cert(e.w,r):logits[j]=-torch.inf;certified+=1
                                else:rejected+=1
                    a=int(logits.argmax())
                e.step(o[a])
            rows.append(dict(root=e.w['root'],family=e.w['family'],arm=arm,success=e.ok,steps=e.steps,proxy=e.cost,repeats=e.repeats,stale_rejections=e.rejects,exact_excluded=e.excluded,ldt_proposals=proposed,ldt_certified=certified,ldt_rejected=rejected,wall_s=time.perf_counter()-start,packet=e.packet,tape=e.tape))
    return rows

def summary(rows):
    out={}
    for a in sorted(set(r['arm'] for r in rows)):
        rs=[r for r in rows if r['arm']==a];wins=sum(r['success'] for r in rs);cost=sum(r['proxy'] for r in rs)
        out[a]=dict(n=len(rs),accepted=wins,success=wins/len(rs),proxy_per_accept=cost/wins if wins else None,mean_steps=sum(r['steps'] for r in rs)/len(rs),ldt_certified=sum(r['ldt_certified'] for r in rs),ldt_rejected=sum(r['ldt_rejected'] for r in rs))
    return out

def export(path,n):
    with path.open('w') as f:
        for i in range(n):
            e=Env(world('train',i),True);w=e.w;messages=[dict(role='system',content='Use synthetic Pocket Goblin query, expand, read, reuse, submit or abstain actions. Cite fresh evidence.'),dict(role='user',content=json.dumps({k:w[k] for k in ('entity','slots','epoch','budget')}))]
            while not e.done:
                o=e.options();e.step(o[e.teacher(o)]);a=e.tape[-1];messages.extend([dict(role='assistant',content=json.dumps(a['action'])),dict(role='tool',content=json.dumps(a['observation']))])
            f.write(json.dumps(dict(root=w['root'],surface='synthetic_fixture_v1',accepted=e.ok,messages=messages))+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('runs/pg01'))
    for k,v in dict(train=96,dev=24,test=32,epochs=4,width=48,loops=4,seed=70919,threads=2).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args();torch.set_num_threads(a.threads);a.out.mkdir(parents=True,exist_ok=True);m,loss=train(a.train,a.epochs,a.seed,a.width,a.loops);ck=a.out/'router.pt';torch.save(dict(weights=m.state_dict(),width=a.width,loops=a.loops),ck)
    out=dict(scope='synthetic CPU fixture; no native MCP or Bonsai calls',accounting='fixed observation proxy, not tokenizer counts',config=vars(a)|{'out':str(a.out)},parameters=sum(p.numel() for p in m.parameters()),train_loss=loss,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest())
    for split in ('dev','test'):
        rows=evaluate(m,split,getattr(a,split));(a.out/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows));out[split]=summary(rows)
    export(a.out/'bonsai_synthetic_sft.jsonl',a.train);(a.out/'summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
