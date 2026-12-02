"""Replay released skill packages on new public-development candidate sets."""
from pathlib import Path
import hashlib
import json
import resource
import sys
import time

import torch
from torch.nn import functional as F
from research_gym.trm_skill_gym import modules as M, tasks as T
from mechinterp.bpd.components import TiedComponentLinear

DEPTHS=(1,2,3,4,6,8,16)


def rollout(model,skill,batch,depth,arm):
    cand=batch['cand'].clone()
    cand[...,T.FS:]=0
    st=model.init_state(batch)
    observed=[]
    hook=model.net_z.register_forward_hook(lambda *_: observed.append(1))
    M.flops_reset()
    start=time.perf_counter()
    feedback=0
    try:
        for d in range(1,depth+1):
            if arm=='reset' and d>1:
                st=model.init_state(batch)
            logits,conf,_,st=model.visit(cand,batch,st,depth)
            pred=T.decide(skill,logits,batch['mask'])
            if arm=='adaptive' and bool((conf.sigmoid()>=.85).all()):
                break
            if arm=='verifier_feedback' and d==depth-1:
                ok,diag=T.verify(skill,batch,pred)
                cand=cand.clone()
                cand[...,T.FS]=batch['mask']
                cand[...,T.FS+1]=ok.float()[:,None]*batch['mask']
                cand[...,T.FS+2:T.FS+4]=diag
                feedback+=1
        elapsed=(time.perf_counter()-start)*1000
        flops=M.flops_read()
    finally:
        hook.remove()
    assert len(observed)==d*model.cfg['cycles']*(1+model.cfg['latent_steps'])
    return T.exact(skill,batch,pred).tolist(),pred.int().tolist(),dict(visits=len(observed),outer_steps=d,
        generated_tokens=0,feedback_calls=feedback,latency_ms=elapsed,core_matmul_flops=flops,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def experiment(package,out):
    meta=json.loads((package/'module_config.json').read_text())
    evidence=json.loads((package/'evaluation_receipts.json').read_text())
    file=package/'weights.pt'
    digest=hashlib.file_digest(file.open('rb'),'sha256').hexdigest()
    assert digest==evidence['weights_sha256']
    model=M.SkillModule(meta['config'])
    saved=torch.load(file,weights_only=True,map_location='cpu')
    assert saved['config']==meta['config']
    model.load_state_dict(saved['state_dict'])
    model.eval().requires_grad_(False)
    skill=meta['skill']
    families=T.FAMILIES[skill]['dev']
    def cases(offset,n):
        return T.make_batch(skill,families,'dev_eval',offset,n)
    qual=cases(70100,64)
    r=meta['config']['visits']
    hit,_,_=rollout(model,skill,qual,r,'dense')
    report={'package':package.name,'skill':skill,'checkpoint_sha256':digest,'original_evidence':evidence,
        'qualification':{'correct':sum(hit),'n':64,'threshold':40,'chance': 'uniform random mask: 2^(-active slots)' if T.LABEL_KIND[skill]!='single' else 'uniform valid candidate, ties accepted',
        'by_root':hit,'passed':sum(hit)>=40}, 'ncri':None,'ncki':None,'rows':[]}
    if sum(hit)>=40:
        linear=model.net_z.layers[0]['b']
        xs=[]
        hook=linear.register_forward_pre_hook(lambda _,args:xs.append(args[0].detach().reshape(-1,linear.in_features)))
        rollout(model,skill,cases(70000,64),r,'dense')
        hook.remove()
        x=torch.cat(xs)
        # Overcomplete native factors start at the recovered weight's SVD; use a truncated
        # width and actual activation regression so the fitted result can differ from SVD.
        k=min(16,linear.out_features//2)
        bpd=TiedComponentLinear(linear,c=k)
        opt=torch.optim.Adam([bpd.V,bpd.U],lr=.001)
        rng=torch.Generator().manual_seed(608)
        for _ in range(96):
            a=x[torch.randint(len(x),(128,),generator=rng)]
            loss=F.mse_loss(a@bpd.V@bpd.U,a@linear.weight.T)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        v,u=bpd.V.detach(),bpd.U.detach()
        order=(v.norm(dim=0)*u.norm(dim=1)).argsort(descending=True)
        rank=4
        top=order[:rank]
        rand=torch.randperm(k,generator=rng)[:rank]
        w=linear.weight.detach().clone()
        left,s,right=torch.linalg.svd(w,full_matrices=False)
        reconstruction=(v@u).T
        weights={'dense':w,'reset':w,'adaptive':w,'verifier_feedback':w,'sham':(w-reconstruction)+reconstruction,
            'reconstruction':reconstruction,'bpd_keep':(v[:,top]@u[top]).T,'bpd_ablate':w-(v[:,top]@u[top]).T,
            'random_keep':(v[:,rand]@u[rand]).T,'random_ablate':w-(v[:,rand]@u[rand]).T,
            'shuffled_keep':(v[:,order[-rank:]]@u[order[-rank:]]).T,
            'svd_keep':(left[:,:rank]*s[:rank])@right[:rank]}
        report['factors']={'site':'net_z.layers.0.b','rank':rank,'total':k,'selected':top.tolist(),
            'relative_weight_residual':float((w-reconstruction).norm()/w.norm()),'execution':'materialized dense matrices; identical matrix FLOPs'}
        torch.save({'V':v,'U':u,'source_sha256':digest},out/(package.name+'.factors.pt'))
        dev=cases(70300,64)
        with torch.no_grad():
            for arm,mat in weights.items():
                linear.weight.copy_(mat)
                for i in range(64):
                    case={key:value[i:i+1] for key,value in dev.items()}
                    for d in DEPTHS:
                        correct,pred,cost=rollout(model,skill,case,d,arm)
                        report['rows'].append(dict(root=f'{families[i%len(families)]}/{470300+i}',arm=arm,depth=d,
                            prediction=pred[0],target=case['label'][0].int().tolist(),correct=bool(correct[0]),**cost))
            linear.weight.copy_(w)
    (out/(package.name+'.json')).write_text(json.dumps(report))


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    package,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    experiment(package,out)
