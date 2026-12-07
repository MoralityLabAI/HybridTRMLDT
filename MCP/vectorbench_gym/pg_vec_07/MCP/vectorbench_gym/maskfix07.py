"""Post-audit mask-safe readout patch; PG07 frozen training code stays intact."""
import argparse,json,math,time,resource
from pathlib import Path
import numpy as np
import torch
from .pilot07 import VariableRanker,collect,tensors,digest,AUDIT,BATCH
from .pilot04 import config,atomic_json
from .neural import D
from .gym import ranking

class MaskSafeRanker(VariableRanker):
    def forward(self,x,mask,z):
        logits=self.term_gate(z).squeeze(-1);w=logits.sigmoid()*mask
        weight=w[:,None,:,None];m=mask[:,None,:,None];h=None
        for t in range(x.shape[1]):
            e=self.enc(x[:,t]);v=e if h is None else e+.5*h
            q,k,val=self.qkv(v).chunk(3,-1)
            a=((q@k.transpose(-1,-2))/math.sqrt(D)+w.clamp_min(1e-6).log()[:,None,None,:]).masked_fill(~mask[:,None,None,:],-1e4).softmax(-1)
            h=self.norm(v+self.proj(a@val));h=self.norm2(h+self.ff(h))*m
        mean=(h*weight).sum(-2)/weight.sum(-2).clamp_min(1e-6);mx=(h*weight).masked_fill(~m,-1e4).amax(-2)
        channel=x[:,-1,:,:,0]*w[:,None,:];top=channel.topk(min(2,channel.shape[-1]),dim=-1).values
        bm=x[:,-1,:,:,3].masked_fill(~mask[:,None,:],0).amax(-1)
        prior=torch.where(mask.sum(-1,keepdim=True)>1,top.prod(-1)+.05*top.mean(-1),1.05*top[...,0])+.01*bm
        prior=(prior-prior.amin(-1,keepdim=True))/(prior.amax(-1,keepdim=True)-prior.amin(-1,keepdim=True)).clamp_min(1e-8)
        return 4*prior+self.read(torch.cat([mean,mx],-1)).squeeze(-1),logits

@torch.inference_mode()
def replay(out):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);out=Path(out);f,base,_,gate=config();freeze=json.loads((out/'freeze.json').read_text());assert freeze['source_sha256']==digest(Path(__file__).with_name('pilot07.py'))
    old=json.loads((out/'audit.json').read_text());assert old['freeze_sha256']==digest(out/'freeze.json');rows=collect(AUDIT,(0,3,6),base,gate,f['selection']['penalty']);x,m,z,_,_=tensors(rows);expected={(v['arm'],v['root'],v['qi'],v['noise']):v['rank'] for v in old['raw']};total=0;perm_matches=0;max_diff=0.;score_diff=0.;rng=torch.Generator().manual_seed(707)
    for arm,hash in freeze['checkpoint_sha256'].items():
        p=out/f'{arm}.pt';assert digest(p)==hash;model=MaskSafeRanker().eval();ref=VariableRanker().eval();state=torch.load(p,weights_only=True);model.load_state_dict(state);ref.load_state_dict(state)
        for i in range(0,len(rows),BATCH):
            xx=x[i:i+BATCH];mm=m[i:i+BATCH];zz=z[i:i+BATCH];a,l=model(xx,mm,zz);b,k=ref(xx,mm,zz);perm=torch.randperm(mm.shape[-1],generator=rng);c,h=model(xx[:,:,:,perm],mm[:,perm],zz[:,perm]);score_diff=max(score_diff,float((a-b).abs().max()));max_diff=max(max_diff,float((a-c).abs().max()))
            for r,aa,cc in zip(rows[i:i+BATCH],a.numpy(),c.numpy()):
                rank=r['ids'][ranking(aa)].tolist();assert rank==expected[arm,r['root'],r['qi'],r['noise']];total+=1;perm_matches+=int(rank==r['ids'][ranking(cc)].tolist())
    receipt=dict(status='POST_AUDIT_REPLAY',source_sha256=digest(__file__),original_freeze_sha256=digest(out/'freeze.json'),original_audit_sha256=digest(out/'audit.json'),rank_matches=total,permuted_rank_matches=perm_matches,max_original_score_delta=score_diff,max_permuted_score_delta=max_diff,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024);atomic_json(out/'maskfix_replay.json',receipt);print(json.dumps(receipt,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();replay(a.out)
