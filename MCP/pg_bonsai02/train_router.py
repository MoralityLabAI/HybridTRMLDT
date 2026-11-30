"""CPU-only pooled SetTRM-style proxy and independent LDT proposal head for PG02.
This checkpoint is intentionally separate from the native MCP-02 model format.
"""
from __future__ import annotations
import argparse, hashlib, json, random, subprocess, time, sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

class SetTRM(nn.Module):
    def __init__(self, width=48, visits=4):
        super().__init__()
        self.width, self.visits = width, visits
        self.enc = nn.Sequential(nn.Linear(22,width),nn.GELU(),nn.LayerNorm(width))
        self.z = nn.GRUCell(width,width)
        self.y = nn.GRUCell(width,width)
        self.rank = nn.Sequential(nn.Linear(3*width,width),nn.GELU(),nn.Linear(width,1))
        self.ldt = nn.Sequential(nn.Linear(2*width,width),nn.GELU(),nn.Linear(width,3))
    def forward(self,x,h=None):
        c=self.enc(x);p=c.mean(0,keepdim=True);y=torch.zeros_like(p) if h is None else h
        z=torch.zeros_like(p)
        for _ in range(self.visits):
            z=self.z(p+y,z)
            y=self.y(z,y)
        ys=y.expand(len(c),-1);zs=z.expand(len(c),-1)
        return self.rank(torch.cat([c,ys,zs],-1)).squeeze(-1),self.ldt(torch.cat([c,ys],-1)),y

def rows(path,split):
    seen=set()
    for p in sorted((path/split).glob("nav-*.jsonl")):
        for line in p.open():
            r=json.loads(line)
            if r["split"]!=split or r["root"] in seen or not r["root"].startswith("pg02/"+split+"/"):
                raise ValueError("split/duplicate violation")
            seen.add(r["root"]);yield r

def losses(model,d,h):
    x=torch.tensor(d["features"],dtype=torch.float32)
    valid=torch.tensor(d["valid"],dtype=torch.bool)
    labs=torch.tensor(d["ldt"],dtype=torch.long)
    logits,ldt,h=model(x,h)
    assert x.shape[-1]==22 and valid.any() and valid[d["target"]]
    # Multi-positive listwise loss and a weak tie-break target for the efficient teacher.
    rank=torch.logsumexp(logits,0)-torch.logsumexp(logits[valid],0)
    rank=rank+0.20*F.cross_entropy(logits[None],torch.tensor([d["target"]]))
    mask=labs>=0
    ldtloss=F.cross_entropy(ldt[mask],labs[mask],weight=torch.tensor([1.,2.,1.5])) if mask.any() else logits.sum()*0.
    return rank+0.35*ldtloss,h

def fit(args):
    torch.manual_seed(args.seed);torch.set_num_threads(args.threads)
    rng=random.Random(args.seed)
    train=list(rows(args.data,"train"))
    if not train:raise ValueError("no train decisions; run generate.mjs")
    m=SetTRM(args.width,args.visits)
    opt=torch.optim.AdamW(m.parameters(),lr=args.lr,weight_decay=.01)
    rng.shuffle(train);i=0;logs=[];started=time.perf_counter()
    for step in range(args.steps):
        opt.zero_grad();loss=[]
        for _ in range(args.batch):
            if i==len(train):rng.shuffle(train);i=0
            seq=train[i]["decisions"];i+=1;h=None;chunk=[]
            for j,d in enumerate(seq):
                l,h=losses(m,d,h);chunk.append(l)
                if (j+1)%16==0:
                    loss.append(torch.stack(chunk).mean());chunk=[];h=h.detach()
            if chunk:loss.append(torch.stack(chunk).mean())
        l=torch.stack(loss).mean();l.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if step%100==0 or step+1==args.steps:logs.append([step+1,float(l.detach())]);print(logs[-1],flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"weights":m.state_dict(),"width":args.width,"visits":args.visits,"format":"pg02-pooled-recurrent-v1"},args.out)
    print(json.dumps({"parameters":sum(p.numel() for p in m.parameters()),"train_roots":len(train),"steps":args.steps,"loss":logs,"seconds":time.perf_counter()-started,"sha256":hashlib.sha256(args.out.read_bytes()).hexdigest()}))

@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(args.threads)
    if args.split=="test" and not args.locked_test:raise ValueError("locked test needs explicit flag")
    b=torch.load(args.out,map_location="cpu",weights_only=True);m=SetTRM(b["width"],b["visits"]);m.load_state_dict(b["weights"]);m.eval()
    bridge=Path(__file__).with_name("router_bridge.mjs")
    p=subprocess.Popen(["node",str(bridge)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    def call(q):
        p.stdin.write(json.dumps(q)+"\n");p.stdin.flush();r=json.loads(p.stdout.readline())
        if "error" in r:raise ValueError(r["error"])
        return r
    res={}
    try:
        for arm in ["oracle","trm","trm_reset","trm_exact_gate","trm_ldt_gate"]:
            accepted=calls=cost=proposed=blocked=certified=0;started=time.perf_counter()
            for i in range(args.n):
                o=call({"op":"reset","split":args.split,"index":i,"mode":"oracle" if arm=="oracle" else "learned"});h=None
                while not o["done"]:
                    if arm=="oracle":a=o["teacher"]
                    else:
                        x=torch.tensor(o["features"],dtype=torch.float32);scores,logits,h=m(x,None if arm=="trm_reset" else h)
                        if arm=="trm_exact_gate":
                            scores[torch.tensor(o["certifiable"],dtype=torch.bool)]=-torch.inf
                        elif arm=="trm_ldt_gate":
                            for j,(pred,cert) in enumerate(zip(logits.argmax(-1).tolist(),o["certifiable"])):
                                if o["actions"][j]["tool"]=="read_evidence" and pred==2:
                                    proposed+=1
                                    if cert:scores[j]=-torch.inf;certified+=1
                                    else:blocked+=1
                        a=int(scores.argmax())
                    o=call({"op":"step","index":a,"mode":"oracle" if arm=="oracle" else "learned"})
                accepted+=int(o["accepted"]);calls+=o["calls"];cost+=o["observation_bytes"]
            res[arm]={"n":args.n,"accepted":accepted,"calls":calls,"observation_bytes":cost,"bytes_per_accept":cost/accepted if accepted else None,"ldt_proposals":proposed,"ldt_blocked":blocked,"ldt_certified":certified,"wall_seconds":time.perf_counter()-started}
            print(arm,res[arm],flush=True)
    finally:
        p.stdin.close();p.wait(timeout=10)
    result=args.out.with_suffix("."+args.split+".json");result.write_text(json.dumps(res,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["fit","evaluate"]);p.add_argument("--data",type=Path,default=Path("runs/pg02"));p.add_argument("--out",type=Path,default=Path("runs/pg02/router.pt"));p.add_argument("--threads",type=int,default=4);p.add_argument("--width",type=int,default=48);p.add_argument("--visits",type=int,default=4);p.add_argument("--steps",type=int,default=10000);p.add_argument("--batch",type=int,default=8);p.add_argument("--lr",type=float,default=3e-4);p.add_argument("--seed",type=int,default=70919);p.add_argument("--split",choices=["dev","test"],default="dev");p.add_argument("--n",type=int,default=512);p.add_argument("--locked-test",action="store_true");a=p.parse_args()
    if not 1<=a.threads<=4:raise ValueError("CPU threads cap is 4")
    (fit if a.mode=="fit" else evaluate)(a)
