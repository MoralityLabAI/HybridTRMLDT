"""Bridge test: do neural activations of the Stagecraft TRM obey the spectral certificates?"""
from __future__ import annotations
import argparse, copy, json, math, os, sys, time
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k,"4")
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(4)
try: torch.set_num_interop_threads(1)
except RuntimeError: pass
REPO=Path("C:/Users/patri/.gemini/antigravity/scratch/HybridTRMLDT-stagecraft-trm-compact-01")
sys.path.insert(0,str(REPO))
from research_gym.stagecraft_trm_compact.trajectory_env import NUM_GATES, SEQ_LEN, TOK_ACT_ASSIGN_BASE, TOK_ACT_DECIDE_UNSAT, SafeStagecraftKeyring, StagecraftSearchEnv, puzzle_structural_fingerprint
from research_gym.stagecraft_trm_compact import stagecraft_engine_pinned as sce
from research_gym.stagecraft_trm_compact.compact_trm import CompactFaithfulTRM, CompactTRMSpec
CKPT=REPO/"experiments/stagecraft_trm_compact_01/checkpoints_local/foundry_5m_stagecraft/latest_resume.pt"
OUT_DIR=Path(__file__).resolve().parent/"results"
TOL_IDENT=1e-3; TOL_OBEY=1e-2

def load_model(ckpt_path=CKPT):
    ckpt=torch.load(ckpt_path,map_location="cpu",weights_only=False)
    spec=CompactTRMSpec.from_dict(ckpt["spec"])
    model=CompactFaithfulTRM(spec)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model, ckpt

def run_forward(model,tokens,task_id,intervention_fn=None,capture=True):
    x=torch.tensor([tokens],dtype=torch.long)
    tids=torch.tensor([task_id],dtype=torch.long)
    with torch.no_grad():
        out=model(x,task_ids=tids,record_trace=True,record_inner_traces=True,capture_states=capture,intervention_fn=intervention_fn)
    return out

def collect_states(out):
    rows=[]
    for tr in out.traces:
        rows.append({"step_idx":tr.step_idx,"sup_step":tr.sup_step,"kind":tr.kind,"y":tr.y_state,"z":tr.z_state})
    return rows

def action_probs(out):
    lg=out.final_logits[0,0,TOK_ACT_ASSIGN_BASE:TOK_ACT_DECIDE_UNSAT+1].float()
    return F.softmax(lg,dim=-1)

def gen_puzzle(kr,split,root,structure,W,K,amb="unique",G=NUM_GATES,T=2):
    pub,man=sce.generate_stagecraft_puzzle(kr,split,root,structure_id=structure,G=G,T=T,K=K,W=W,target_ambiguity=amb)
    return pub,man

def build_scb_pair(kr,root=600_001,structure="venetian_clockwork",W=2,K=3):
    base_pub,base_man=gen_puzzle(kr,"train",root,structure,W,K,amb="unique")
    rk=kr.derive_root_key("train",root+50_000_000)
    pub_ok,man_ok=sce.generate_counterfactual_repair_task(base_pub,base_man,rk,expect_repairable=True)
    pub_no,man_no=sce.generate_counterfactual_repair_task(base_pub,base_man,rk,expect_repairable=False)
    return {"pair":"SC-B","base_puzzle":base_pub,"base_manifest":base_man,
            "arms":{"repairable":{"puzzle":pub_ok,"manifest":man_ok,"label":"repair_possible=true min_hamming=%s"%man_ok["min_hamming_distance"]},
                    "unsat":{"puzzle":pub_no,"manifest":man_no,"label":"repair_possible=false min_hamming=null"}}}

def build_sca_pair(kr,root_a=600_101,root_b=600_102,structure="jacobean_alchemist",W=3,K=3):
    pub_a,man_a=gen_puzzle(kr,"train",root_a,structure,W,K,amb="unique")
    pub_b,man_b=gen_puzzle(kr,"fresh_transfer",root_b,structure,W,K,amb="unique")
    cut=max(1,NUM_GATES//2)
    pa=copy.deepcopy(pub_a); pb=copy.deepcopy(pub_b)
    sa=tuple(man_a["solutions"][0]); sb=tuple(man_b["solutions"][0])
    pa["locked_gates"]={str(g):int(sa[g]) for g in range(cut)}
    pb["locked_gates"]={str(g):int(sb[g]) for g in range(cut)}
    return {"pair":"SC-A","cut":cut,
            "arms":{"root_train":{"puzzle":pa,"manifest":man_a,"label":"planted=%s count=%d"%(list(sa),man_a["exact_solution_count"])},
                    "root_fresh":{"puzzle":pb,"manifest":man_b,"label":"planted=%s count=%d"%(list(sb),man_b["exact_solution_count"])}}}

def build_sce_pair(kr,root=600_201,structure="red_proscenium",W=2,K=3):
    pub_t,man_t=gen_puzzle(kr,"train",root,structure,W,K,amb="unique")
    pub_f,man_f=gen_puzzle(kr,"fresh_transfer",root,structure,W,K,amb="unique")
    firewall={}
    try:
        kr.derive_root_key("sealed_confirm",root); firewall["sealed_confirm_blocked"]=False
    except PermissionError as e:
        firewall["sealed_confirm_blocked"]=True; firewall["error"]=str(e)[:80]
    firewall["sealed_confirm_attempts"]=kr.sealed_confirm_attempts
    return {"pair":"SC-E","firewall":firewall,
            "arms":{"split_train":{"puzzle":pub_t,"manifest":man_t,"label":"split=train"},
                    "split_fresh":{"puzzle":pub_f,"manifest":man_f,"label":"split=fresh_transfer"}}}

def build_sham_donor(kr,root=600_301,structure="venetian_clockwork",W=1,K=3):
    pub_s,man_s=gen_puzzle(kr,"train",root,structure,W,K,amb="multi")
    return {"puzzle":pub_s,"manifest":man_s}

def build_clifford_gammas(d=4):
    dtype=torch.float64; cdt=torch.complex128
    I2=torch.eye(2,dtype=cdt)
    px=torch.tensor([[0.,1.],[1.,0.]],dtype=cdt)
    py=torch.tensor([[0.,-1j],[1j,0]],dtype=cdt)
    pz=torch.tensor([[1.,0.],[0.,-1.]],dtype=cdt)
    z=torch.zeros(2,2,dtype=cdt)
    def blk(a,b,c,dd): return torch.cat([torch.cat([a,b],dim=1),torch.cat([c,dd],dim=1)],dim=0)
    g1=blk(z,px,px,z); g2=blk(z,py,py,z); g3=blk(z,pz,pz,z); g4=blk(I2,z,z,-I2)
    gammas=[g1,g2,g3,g4]
    for i in range(d):
        for j in range(d):
            if i!=j:
                ac=gammas[i]@gammas[j]+gammas[j]@gammas[i]
                assert torch.allclose(ac,torch.zeros_like(ac),atol=1e-12),(i,j)
        sq=gammas[i]@gammas[i]
        assert torch.allclose(sq,torch.eye(4,dtype=cdt),atol=1e-12),i
    return gammas

def cert_a_dirac(x,y,w=None):
    x=torch.as_tensor(x,dtype=torch.float64).reshape(-1)
    y=torch.as_tensor(y,dtype=torch.float64).reshape(-1)
    n=x.numel()
    if w is None:
        w=torch.full((n,),1.0/math.sqrt(n),dtype=torch.float64)
    w=torch.as_tensor(w,dtype=torch.float64).reshape(-1)
    d2=float((w**2*(x-y)**2).sum())
    return d2,w

def satisfaction_fraction(puzzle,proposal):
    cons=sce._attach_allowed_sets(puzzle["constraints"])
    if proposal=="UNSAT":
        v=sce.StagecraftOracle.verify(puzzle,"UNSAT")
        return (1.0 if v["hard_floor_pass"] else 0.0),v,[]
    traj=tuple(int(x) for x in proposal)
    vec=[]
    for c in cons:
        tup=tuple(traj[g] for g in c["scope"])
        vec.append(1.0 if tup in c["_allowed_set"] else 0.0)
    v=sce.StagecraftOracle.verify(puzzle,traj)
    frac=sum(vec)/max(1,len(vec))
    return frac,v,vec

def cert_d_satisfaction(puzzle,proposals):
    rows=[]
    for name,prop in proposals:
        frac,v,vec=satisfaction_fraction(puzzle,prop)
        rows.append({"name":name,"frac":frac,"hard":bool(v["hard_floor_pass"]),"vec":vec})
    n_con=max((len(r["vec"]) for r in rows if r["vec"]),default=1)
    S=np.zeros((len(rows),n_con))
    for i,r in enumerate(rows):
        if r["vec"]: S[i,:len(r["vec"])]=r["vec"]
    G=(S.T@S)/max(1,len(rows))
    ev=np.linalg.eigvalsh(G)
    val=float(ev.max()); mn=float(ev.min())
    Iminus=np.eye(G.shape[0])-G
    evp=np.linalg.eigvalsh(Iminus)
    proj_min=float(evp.min())
    sv=np.linalg.svd(S,compute_uv=False)
    return {"n_rollouts":len(rows),
            "satisfaction_fractions":[round(r["frac"],4) for r in rows],
            "hard_floor_passes":[bool(r["hard"]) for r in rows],
            "G_eigs_min":mn,"G_val_max":val,"one_minus_val":1.0-val,
            "projector_IminusG_eigs_min":proj_min,
            "min_vs_one_minus_val_absdiff":abs(proj_min-(1.0-val)),
            "obey_within_tol":bool(abs(proj_min-(1.0-val))<=TOL_IDENT),
            "S_singular_vals":[round(float(x),4) for x in sv[:6]]}

def cert_c3_oracle(puzzle,proposals):
    rows=[]
    for name,prop in proposals:
        frac,v,vec=satisfaction_fraction(puzzle,prop)
        rows.append({"name":name,"hard":bool(v["hard_floor_pass"]),"quality":float(v["verified_staging_quality"]),"ptype":v["proposal_type"]})
    leak=any((not r["hard"]) and r["quality"]>0 for r in rows)
    unsat_ok=all(r["quality"]==1.0 for r in rows if r["ptype"]=="UNSAT" and r["hard"])
    return {"rows":rows,"quality_leak_off_hard_floor":bool(leak),"unsat_certified_quality_one":bool(unsat_ok)}

def cert_e_temperedness(states_pooled,corr_thresh=0.5):
    A=np.asarray(states_pooled,dtype=np.float64)
    if A.ndim==1: A=A.reshape(1,-1)
    C=np.cov(A.T) if A.shape[0]>1 else np.outer(A[0],A[0])
    ev=np.linalg.eigvalsh(C)
    lam=float(ev.max())
    std=np.sqrt(np.diag(C)+1e-30)
    corr=np.nan_to_num(C/np.outer(std,std))
    adj=(np.abs(corr)>corr_thresh)&~np.eye(A.shape[1],dtype=bool)
    deg=adj.sum(axis=1)
    d=float(deg.mean()) if deg.size else 0.0
    disc=lam*lam-4.0*(d-1.0)
    evc=np.linalg.eigvalsh(corr)
    lamc=float(evc.max())
    disc_c=lamc*lamc-4.0*(d-1.0)
    return {"lambda_max":lam,"graph_mean_degree":d,"graph_max_degree":float(deg.max()) if deg.size else 0.0,
            "discriminant":disc,"gate_open":bool(disc>=-TOL_OBEY),
            "lambda_max_corr":lamc,"discriminant_corr":disc_c,"gate_open_corr":bool(disc_c>=-TOL_OBEY)}

def arm_observation(puzzle):
    env=StagecraftSearchEnv(puzzle)
    toks,meta=env.encode_observation()
    task_id=(4 if env.is_repair else 0)+(env.W-1)
    return toks,task_id,env,meta

def matched_prefix(ta,tb):
    i=0
    while i<min(len(ta),len(tb)) and ta[i]==tb[i]: i+=1
    return i

def pooled_arm_states(rows,matched_positions):
    ys=[];zs=[]
    idx=torch.tensor(sorted(matched_positions),dtype=torch.long)
    for r in rows:
        y=r["y"][0]; z=r["z"][0]
        ys.append(y[idx].reshape(-1,y.shape[-1]))
        zs.append(z[idx].reshape(-1,z.shape[-1]))
    Y=torch.cat(ys,dim=0) if ys else torch.zeros(0)
    Z=torch.cat(zs,dim=0) if zs else torch.zeros(0)
    return Y,Z

def patch_intervention(mode,y_src,z_src,py,pz):
    def _ifn(sid,kind,state):
        if mode in ("z","yz") and kind=="z" and sid==pz: return z_src
        if mode in ("y","yz") and kind=="y" and sid==py: return y_src
        return state
    return _ifn

def run_pair_certs(model,pname,pdata,sham,results,gammas):
    arms=pdata["arms"]; names=list(arms.keys())
    A,B=names[0],names[1]
    obs={}; runs={}
    for nm in names:
        toks,tid,env,meta=arm_observation(arms[nm]["puzzle"])
        obs[nm]={"toks":toks,"task_id":tid}
    lcp=matched_prefix(obs[A]["toks"],obs[B]["toks"])
    matched_pos=list(range(lcp))
    for nm in names:
        out=run_forward(model,obs[nm]["toks"],obs[nm]["task_id"])
        rows=collect_states(out)
        Y,Z=pooled_arm_states(rows,matched_pos)
        runs[nm]={"out":out,"rows":rows,"Y":Y,"Z":Z,"probs":action_probs(out)}
    pa1=arms[A]["puzzle"]; pa2=arms[B]["puzzle"]
    pubfields=["locked_gates","forbidden_candidates","disruption_gate","original_trajectory","disruption_note","G","K","target_width","structure_id"]
    pfe={f:bool(pa1.get(f)==pa2.get(f)) for f in pubfields}
    entry={"arms":{nm:{"label":arms[nm]["label"]} for nm in names},
           "token_lcp_matched_prefix":lcp,"tokens_equal":bool(obs[A]["toks"]==obs[B]["toks"]),
           "public_field_equal":pfe,
           "fingerprints":{nm:puzzle_structural_fingerprint(arms[nm]["puzzle"]) for nm in names}}
    certs={}
    for st,key in (("y","Y"),("z","Z")):
        xa=runs[A][key].reshape(-1).numpy(); xb=runs[B][key].reshape(-1).numpy()
        n=min(len(xa),len(xb))
        d2,_=cert_a_dirac(xa[:n],xb[:n])
        certs["a_dirac_d2_%s"%st]=float(d2)
        scale=0.5*(float((xa[:n]**2).mean())+float((xb[:n]**2).mean()))+1e-30
        certs["a_dirac_rel_%s"%st]=float(d2)/scale
    pa=torch.cat([runs[A]["Y"],runs[A]["Z"]],dim=0).reshape(-1).numpy()
    pb=torch.cat([runs[B]["Y"],runs[B]["Z"]],dim=0).reshape(-1).numpy()
    n=min(len(pa),len(pb))
    d2p,_=cert_a_dirac(pa[:n],pb[:n]); certs["a_dirac_d2_pooled_yz"]=float(d2p)
    scale=0.5*(float((pa[:n]**2).mean())+float((pb[:n]**2).mean()))+1e-30
    certs["a_dirac_rel_pooled_yz"]=float(d2p)/scale
    D=model.spec.d_model
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from certb import cert_b_hg2
    for st,Psel in (("y","Y"),("z","Z")):
        Pa=runs[A][Psel].reshape(-1,D).numpy(); Pb=runs[B][Psel].reshape(-1,D).numpy()
        P=np.vstack([Pa,Pb])
        Cm=np.cov(P.T)
        evals,evecs=np.linalg.eigh(Cm)
        top=evecs[:,-4:][:,::-1]
        xa=runs[A][Psel].reshape(-1,D).mean(axis=0).numpy()
        xb=runs[B][Psel].reshape(-1,D).mean(axis=0).numpy()
        w4=np.full(4,1.0/math.sqrt(4))
        mYA=runs[A]["Y"].reshape(-1,D).mean(axis=0).numpy()
        mYB=runs[B]["Y"].reshape(-1,D).mean(axis=0).numpy()
        mZA=runs[A]["Z"].reshape(-1,D).mean(axis=0).numpy()
        mZB=runs[B]["Z"].reshape(-1,D).mean(axis=0).numpy()
        Uv=np.vstack([mYA,mYB,mZA,mZB])
        Uv=Uv/(np.linalg.norm(Uv,axis=1,keepdims=True)+1e-30)
        xk=Uv@xa; yk=Uv@xb
        cb=cert_b_hg2(xk,yk,w4,gammas,Uv)
        certs["b_hg2_%s_d4"%st]=cb["d4"]
        certs["b_hg2_%s_residual_exact"%st]=cb["residual_exact"]
        certs["b_hg2_%s_residual_activation"%st]=cb["residual_activation"]
        certs["b_hg2_%s_gram_offdiag_max"%st]=cb["gram_offdiag_max"]
    entry["certificates"]=certs
    results["pairs"][pname]=entry
    print("[bridge] %s certs %s"%(pname,{k:(round(v,8) if isinstance(v,float) else v) for k,v in certs.items()}),flush=True)
    return entry,runs,obs,lcp

def run_interventions(model,pdata,runs,obs,lcp,sham):
    arms=pdata["arms"]; names=list(arms.keys()); A,B=names[0],names[1]
    rec=runs[A]["rows"]
    py=None
    for r in rec:
        if r["kind"]=="y_update" and r["sup_step"]==1: py=r["step_idx"]; break
    if py is None:
        for r in rec:
            if r["kind"]=="y_update": py=r["step_idx"]; break
    pz=max(0,py-1)
    rowB={r["step_idx"]:r for r in runs[B]["rows"]}
    y_B=rowB[py]["y"][0].clone()
    z_Bp=None
    for r in runs[B]["rows"]:
        if r["step_idx"]==pz and r["kind"]=="z_update": z_Bp=r["z"][0].clone(); break
    if z_Bp is None: z_Bp=rowB[pz]["z"][0].clone()
    stoks,stid,senv,smeta=arm_observation(sham["puzzle"])
    sout=run_forward(model,stoks,stid)
    srows=collect_states(sout)
    srow={r["step_idx"]:r for r in srows}
    y_s0=srow[py]["y"][0].clone()
    z_s0=None
    for r in srows:
        if r["step_idx"]==pz and r["kind"]=="z_update": z_s0=r["z"][0].clone(); break
    if z_s0 is None: z_s0=srow[pz]["z"][0].clone()
    def nm_match(src,tgt):
        s=src.unsqueeze(0); t=tgt.unsqueeze(0)
        return (s*(t.norm(dim=(1,2),keepdim=True)/s.norm(dim=(1,2),keepdim=True).clamp_min(1e-6)))[0]
    y_sham=nm_match(y_s0,y_B); z_sham=nm_match(z_s0,z_Bp)
    clean_tensor_y=torch.stack([r["y"][0] for r in rec],dim=0)  # [steps,L,D]
    clean_tensor_z=torch.stack([r["z"][0] for r in rec],dim=0)
    def full_tensor(rws):
        return torch.stack([r["y"][0] for r in rws],dim=0), torch.stack([r["z"][0] for r in rws],dim=0)
    out={"py":py,"pz":pz}
    results={}
    for tag,ys,zs in (("genuine",y_B,z_Bp),("sham",y_sham,z_sham)):
        for mode in ("y","z","yz"):
            ifn=patch_intervention(mode,ys.unsqueeze(0),zs.unsqueeze(0),py,pz)
            o=run_forward(model,obs[A]["toks"],obs[A]["task_id"],intervention_fn=ifn,capture=True)
            rws=collect_states(o)
            ty,tz=full_tensor(rws)
            if mode in ("y","yz"):
                base=clean_tensor_y; pt=ty
            else:
                base=clean_tensor_z; pt=tz
            delta=pt-base
            blksteps=[py] if mode in ("y","yz") else [pz]
            outside=torch.ones(delta.shape,dtype=torch.bool)
            for bs in blksteps:
                outside[bs]=False
            leak=float((delta[outside]).norm())/(float(delta.norm())+1e-30)
            results["%s_%s_leak_outside_block"%(mode,tag)]=leak
            results["%s_%s_delta_norm"%(mode,tag)]=float(delta.norm())
    out["blockwrite"]=results
    # edit-invariance mask from sham y-edit invariance on full y tensor
    ifn=patch_intervention("y",y_sham.unsqueeze(0),z_sham.unsqueeze(0),py,pz)
    osh=run_forward(model,obs[A]["toks"],obs[A]["task_id"],intervention_fn=ifn,capture=True)
    rsh=collect_states(osh); ty_s,_=full_tensor(rsh)
    dsh=(ty_s-clean_tensor_y).abs()
    thr=float(torch.quantile(dsh.flatten().float(),0.70))
    M=dsh<=thr
    out["mask"]={"quantile_thr":thr,"mask_fraction_invariant":float(M.float().mean())}
    mc={}
    for tag,ys in (("genuine",y_B),("sham",y_sham)):
        ifn=patch_intervention("y",ys.unsqueeze(0),z_Bp.unsqueeze(0) if tag=="genuine" else z_sham.unsqueeze(0),py,pz)
        o=run_forward(model,obs[A]["toks"],obs[A]["task_id"],intervention_fn=ifn,capture=True)
        rws=collect_states(o); ty,_=full_tensor(rws)
        delta=ty-clean_tensor_y
        denom=float(delta.norm())+1e-30
        mc["y_maskcommute_%s"%tag]=float((M*delta).norm())/denom
    out["maskcommute_y"]=mc
    return out

def rec_rows_at(rows,step):
    for r in rows:
        if r["step_idx"]==step: return r
    return rows[-1]

def pair_proposals(pdata):
    arms=pdata["arms"]; names=list(arms.keys())
    per=[]
    for nm in names:
        puz=arms[nm]["puzzle"]; man=arms[nm]["manifest"]
        plist=[]
        bt=man.get("base_trajectory")
        if bt: plist.append(("base_trajectory_%s"%nm,list(bt)))
        ors=man.get("optimal_repairs")
        if ors: plist.append(("optimal_repair_%s"%nm,list(ors[0])))
        sols=man.get("solutions")
        if sols: plist.append(("planted_sol_%s"%nm,list(sols[0])))
        plist.append(("unsat_decl_%s"%nm,"UNSAT"))
        if bt:
            alt=list(bt); locked=arms[nm]["puzzle"].get("locked_gates") or {}
            if locked:
                g0=int(min(locked.keys())); alt[g0]=(alt[g0]+1)%puz["K"]
                plist.append(("past_gate_altered_%s"%nm,alt))
        elif sols:
            alt=list(sols[0]); locked=arms[nm]["puzzle"].get("locked_gates") or {}
            if locked:
                g0=int(min(locked.keys())); alt[g0]=(alt[g0]+1)%puz["K"]
                plist.append(("past_gate_altered_%s"%nm,alt))
        per.append((nm,puz,plist))
    return per
def main():
    t0=time.time()
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    model,ckpt=load_model()
    print("[bridge] model loaded total_params=%d step=%s"%(model.count_total_parameters(),ckpt.get("step")),flush=True)
    kr=SafeStagecraftKeyring()
    pairs=[("SC-B",build_scb_pair(kr)),("SC-A",build_sca_pair(kr)),("SC-E",build_sce_pair(kr))]
    sham=build_sham_donor(kr)
    results={"checkpoint":str(CKPT),"spec":model.spec.to_dict(),"pairs":{},"firewall":pairs[2][1]["firewall"]}
    gammas=build_clifford_gammas(4)
    for pname,pdata in pairs:
        print("[bridge] analyzing pair %s"%pname,flush=True)
        entry,runs,obs,lcp=run_pair_certs(model,pname,pdata,sham,results,gammas)
        iv=run_interventions(model,pdata,runs,obs,lcp,sham)
        entry["interventions"]=iv
        props=pair_proposals(pdata)
        satper={}
        c3or={}
        for nm,puz,plist in props:
            satper[nm]=cert_d_satisfaction(puz,plist)
            c3or[nm]=cert_c3_oracle(puz,plist)
        entry["c1_satisfaction_per_arm"]=satper
        entry["c3_oracle_per_arm"]=c3or
        sat=satper[list(satper.keys())[0]]
        pooled=torch.cat([runs[list(pdata["arms"].keys())[0]]["Y"],runs[list(pdata["arms"].keys())[1]]["Y"]],dim=0).reshape(-1,model.spec.d_model).numpy()
        te=cert_e_temperedness(pooled)
        entry["c3_temperedness_y"]=te
        results["pairs"][pname]=entry
        print("[bridge] %s iv=%s sat_ok=%s disc=%s"%(pname,{k:round(v,4) for k,v in iv.items() if isinstance(v,float)},sat["obey_within_tol"],round(te["discriminant"],4)),flush=True)
    json.dump(results,open(OUT_DIR/"bridge_certs.json","w"),indent=1,default=str)
    print("[bridge] elapsed",round(time.time()-t0,1),flush=True)

if __name__=="__main__":
    main()
